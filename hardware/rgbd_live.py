"""Local, read-only D435 RGB/depth stream and camera-frame measurements.

Depth is aligned to the color image. Coordinates are in meters in the
RealSense optical frame (+x right, +y down, +z forward). No robot transform
is implied. Aligned depth can have holes and errors near object boundaries.
"""

from dataclasses import dataclass, field
from time import monotonic
from typing import Any

import numpy as np

from realsense_local import (
    enumerate_devices,
    is_standard_d435,
    load_sdk,
    select_d435,
)


@dataclass(frozen=True)
class Intrinsics:
    width: int
    height: int
    fx: float
    fy: float
    ppx: float
    ppy: float
    distortion: str = "none"
    coefficients: tuple[float, ...] = ()
    _native: Any = field(default=None, repr=False, compare=False)
    _sdk: Any = field(default=None, repr=False, compare=False)

    @classmethod
    def from_sdk(cls, value, sdk):
        return cls(
            value.width,
            value.height,
            value.fx,
            value.fy,
            value.ppx,
            value.ppy,
            str(value.model),
            tuple(value.coeffs),
            value,
            sdk,
        )

    def deproject(self, u, v, depth):
        if not (
            np.isfinite([u, v, depth, self.fx, self.fy]).all()
            and 0 <= u < self.width
            and 0 <= v < self.height
            and depth > 0
            and self.fx > 0
            and self.fy > 0
        ):
            return None
        if self._native is None:
            if self.distortion != "none":
                return None
            return np.array(
                [
                    (u - self.ppx) * depth / self.fx,
                    (v - self.ppy) * depth / self.fy,
                    depth,
                ],
                dtype=np.float64,
            )
        rs = self._sdk
        model = self._native.model
        # The SDK deprojection routine does not accept modified Brown-Conrady.
        if model == rs.distortion.modified_brown_conrady:
            # Invert the SDK's forward projection numerically in normalized
            # image coordinates. Reject nonconvergent or nonfinite solutions.
            x = np.array([(u - self.ppx) / self.fx, (v - self.ppy) / self.fy])
            target = np.array([u, v])

            def project(xy):
                return np.asarray(
                    rs.rs2_project_point_to_pixel(
                        self._native, [float(xy[0]), float(xy[1]), 1.0]
                    )
                )

            for _ in range(12):
                residual = project(x) - target
                if not np.isfinite(residual).all():
                    return None
                if np.linalg.norm(residual) < 0.001:
                    return np.array([x[0] * depth, x[1] * depth, depth])
                eps = 1e-4
                jac = np.column_stack(
                    [
                        (project(x + np.eye(2)[i] * eps) - project(x)) / eps
                        for i in range(2)
                    ]
                )
                try:
                    x -= np.linalg.solve(jac, residual)
                except np.linalg.LinAlgError:
                    return None
            return None
        supported = (
            rs.distortion.none,
            rs.distortion.brown_conrady,
            rs.distortion.inverse_brown_conrady,
            rs.distortion.kannala_brandt4,
            rs.distortion.ftheta,
        )
        if model not in supported:
            return None
        result = np.asarray(
            rs.rs2_deproject_pixel_to_point(
                self._native, [float(u), float(v)], float(depth)
            ),
            dtype=np.float64,
        )
        return result if np.isfinite(result).all() else None


@dataclass
class Frame:
    rgb: np.ndarray
    depth_m: np.ndarray
    monotonic: float
    serial: str
    intrinsics: Intrinsics
    color_timestamp_ms: float = 0.0
    depth_timestamp_ms: float = 0.0
    color_timestamp_domain: str | None = None
    depth_timestamp_domain: str | None = None
    right_ir: Any = field(default=None, repr=False, compare=False)
    imager: str = "rgb"

    def point(self, u, v, radius=2, min_valid=3, max_spread_m=0.035):
        """Median depth in a small ROI; reject holes and depth discontinuities.

        Radius zero permits a single pixel. Returned XYZ is in camera meters.
        """
        if (
            not np.isfinite([u, v]).all()
            or radius < 0
            or min_valid < 1
            or max_spread_m <= 0
            or int(radius) != radius
        ):
            return None
        x, y = round(u), round(v)
        h, w = self.depth_m.shape
        if not (0 <= x < w and 0 <= y < h):
            return None
        r = int(radius)
        roi = self.depth_m[
            max(0, y - r) : min(h, y + r + 1), max(0, x - r) : min(w, x + r + 1)
        ]
        valid = roi[np.isfinite(roi) & (roi > 0)]
        if len(valid) < (1 if r == 0 else min_valid):
            return None
        # A large central 80% spread usually indicates a foreground edge.
        lo, hi = np.percentile(valid, [10, 90])
        if hi - lo > max_spread_m:
            return None
        return self.intrinsics.deproject(x, y, float(np.median(valid)))


@dataclass
class Target:
    pixel: tuple[int, int]
    xyz: np.ndarray
    area_px: int


def red_targets(frame, min_area=100):
    """Find red connected components with usable depth. Lighting dependent.

    This is a color candidate detector. Verify candidates and calibrate the
    camera-to-base transform before using positions for any robot command.
    """
    if min_area < 1:
        raise ValueError("min_area must be positive")
    rgb = frame.rgb.astype(np.int16)
    r, g, b = rgb.transpose(2, 0, 1)
    mask = (r > 70) & (r > 1.45 * g + 15) & (r > 1.35 * b + 15)
    # Downsample by 2 for bounded component work; reject tiny components.
    small = mask[::2, ::2].copy()
    height, width = small.shape
    found = []
    ys, xs = np.nonzero(small)
    for y0, x0 in zip(ys, xs):
        if not small[y0, x0]:
            continue
        small[y0, x0] = False
        stack, component = [(int(y0), int(x0))], []
        while stack:
            y, x = stack.pop()
            component.append((y, x))
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < height and 0 <= nx < width and small[ny, nx]:
                    small[ny, nx] = False
                    stack.append((ny, nx))
        if len(component) * 4 < min_area:
            continue
        pixels = np.asarray(component)
        center = pixels.mean(axis=0)
        # Choose an actual red pixel nearest the centroid.
        y, x = pixels[np.argmin(((pixels - center) ** 2).sum(axis=1))] * 2
        xyz = frame.point(int(x), int(y))
        if xyz is not None:
            found.append(Target((int(x), int(y)), xyz, len(component) * 4))
    return sorted(found, key=lambda item: item.area_px, reverse=True)


class RGBD:
    """Context-managed continuous capture. Starting requires an explicit 'with'."""

    def __init__(self, serial=None, *, right_ir=False):
        self.serial = serial
        self.right_ir = right_ir
        self.ir_align = None
        self.sensor = None
        self.initial_projector = None
        self.projector_suppressed = False
        self.pipeline = self.align = self.sdk = None
        self.scale = None

    def __enter__(self):
        if self.pipeline is not None:
            raise RuntimeError("RGBD already started")
        rs = load_sdk()
        devices = enumerate_devices(rs)
        if self.serial is None:
            candidates = [d for d in devices if is_standard_d435(d)]
            if len(candidates) != 1:
                raise RuntimeError("Connect one D435 or specify its serial number")
            self.serial = candidates[0]["serial_number"]
        select_d435(devices, self.serial)
        pipeline = rs.pipeline()
        config = rs.config()
        config.enable_device(self.serial)
        config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        config.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
        if self.right_ir:
            # Enabling only index 2 makes the IR target of rs.align unambiguous.
            config.enable_stream(rs.stream.infrared, 2, 640, 480, rs.format.y8, 30)
        profile = pipeline.start(config)
        try:
            self.scale = float(
                profile.get_device().first_depth_sensor().get_depth_scale()
            )
            if not np.isfinite(self.scale) or self.scale <= 0:
                raise ValueError("Invalid RealSense depth scale")
            self.sensor = profile.get_device().first_depth_sensor()
            if (
                profile.get_device().get_info(rs.camera_info.serial_number)
                != self.serial
            ):
                raise RuntimeError("Unexpected camera serial")
            if self.right_ir:
                selected = profile.get_stream(rs.stream.infrared, 2)
                if selected.stream_index() != 2:
                    raise RuntimeError("The right infrared imager is unavailable")
                self.ir_align = rs.align(rs.stream.infrared)
            self.align = rs.align(rs.stream.color)
            self.sdk, self.pipeline = rs, pipeline
        except Exception:
            pipeline.stop()
            raise
        return self

    def read(self):
        if self.pipeline is None:
            raise RuntimeError("Start RGBD with a context manager first")
        frames = self.pipeline.wait_for_frames(5000)
        timestamp = monotonic()
        aligned = self.align.process(frames)
        depth, color = aligned.get_depth_frame(), aligned.get_color_frame()
        if not depth or not color:
            raise RuntimeError("Missing aligned depth or color frame")
        # Copy SDK buffers so they remain valid after the next capture.
        rgb = np.asanyarray(color.get_data()).copy()
        raw = np.asanyarray(depth.get_data()).copy()
        if rgb.ndim != 3 or rgb.shape[2] != 3 or raw.shape != rgb.shape[:2]:
            raise ValueError("Unexpected aligned RGB-D frame dimensions")
        intr = Intrinsics.from_sdk(
            depth.profile.as_video_stream_profile().get_intrinsics(), self.sdk
        )
        if (intr.width, intr.height) != (rgb.shape[1], rgb.shape[0]):
            raise ValueError("Aligned intrinsics do not match image dimensions")
        frame = Frame(
            rgb.astype(np.uint8, copy=False),
            raw.astype(np.float32) * self.scale,
            timestamp,
            self.serial,
            intr,
            color.get_timestamp(),
            depth.get_timestamp(),
            str(color.get_frame_timestamp_domain())
            if hasattr(color, "get_frame_timestamp_domain")
            else None,
            str(depth.get_frame_timestamp_domain())
            if hasattr(depth, "get_frame_timestamp_domain")
            else None,
        )

        if self.ir_align is not None:
            ir_pair = self.ir_align.process(frames)
            right = ir_pair.get_infrared_frame(2)
            z = ir_pair.get_depth_frame()
            if not right or not z or right.profile.stream_index() != 2:
                raise RuntimeError("Incomplete right IR and aligned depth")
            raw_ir = np.asanyarray(right.get_data())
            ir_depth = np.asanyarray(z.get_data()).astype(np.float32) * self.scale
            ir_intr = Intrinsics.from_sdk(
                right.profile.as_video_stream_profile().get_intrinsics(), self.sdk
            )
            if raw_ir.shape != ir_depth.shape or raw_ir.shape != (
                ir_intr.height,
                ir_intr.width,
            ):
                raise ValueError("Right infrared and depth sizes disagree")
            frame.right_ir = Frame(
                np.repeat(raw_ir[:, :, None], 3, axis=2),
                ir_depth,
                timestamp,
                self.serial,
                ir_intr,
                right.get_timestamp(),
                z.get_timestamp(),
                str(right.get_frame_timestamp_domain()),
                str(z.get_frame_timestamp_domain()),
                imager="ir2",
            )
        return frame

    def suppress_projector(self, suppress):
        if not self.pipeline or not self.sensor:
            raise RuntimeError("Camera is closed")
        if suppress == self.projector_suppressed:
            return
        key = self.sdk.option.emitter_enabled
        if self.initial_projector is None:
            self.initial_projector = self.sensor.get_option(key)
        self.sensor.set_option(key, 0 if suppress else self.initial_projector)
        self.projector_suppressed = suppress

    def __exit__(self, exc_type, exc, traceback):
        if self.pipeline is not None:
            try:
                if self.projector_suppressed:
                    self.suppress_projector(False)
            finally:
                pipeline, self.pipeline = self.pipeline, None
                self.align = self.ir_align = self.sensor = self.sdk = None
                self.initial_projector = None
                self.projector_suppressed = False
                pipeline.stop()
