"""Two role-bound RGB-D streams. Capture starts only inside the context.

Each backend must implement the RGBD context manager and return Frame objects.
Default backends support the standard D435. Device clocks are compared across
cameras only when both report a shared host time domain. Otherwise the pair
uses host receipt times for preview and cannot be sent for remote inference.
"""

import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from rgbd_live import RGBD, red_targets

MAX_AGE_S = 0.5
MAX_SKEW_S = 0.08
MAX_WITHIN_MS = 80.0
SHARED = {"global_time", "system_time"}


def domain_name(value):
    return str(value).split(".")[-1] if value is not None else ""


def frame_clock(frame):
    """Return a comparable exposure time only for a shared SDK clock."""
    c, d = frame.color_timestamp_ms, frame.depth_timestamp_ms
    if not np.isfinite([c, d]).all() or abs(c - d) > MAX_WITHIN_MS:
        raise ValueError("单相机彩色与深度时间戳不一致")
    cd = domain_name(frame.color_timestamp_domain)
    dd = domain_name(frame.depth_timestamp_domain)
    if not cd or cd != dd:
        raise ValueError("单相机彩色与深度时钟域不一致")
    if cd in SHARED:
        return cd, (c + d) / 2000.0
    return "host_receipt", frame.monotonic


def validate_frame(frame, serial, now, max_age=MAX_AGE_S):
    if frame.serial != serial:
        raise ValueError("相机角色序列号不匹配")
    if not np.isfinite(frame.monotonic) or not 0 <= now - frame.monotonic <= max_age:
        raise ValueError("相机画面已过期或时间异常")
    if (
        frame.rgb.ndim != 3
        or frame.rgb.shape[2] != 3
        or min(frame.rgb.shape[:2]) < 2
        or frame.rgb.dtype != np.uint8
        or frame.depth_m.shape != frame.rgb.shape[:2]
        or (frame.intrinsics.width, frame.intrinsics.height)
        != (frame.rgb.shape[1], frame.rgb.shape[0])
    ):
        raise ValueError("RGB、深度或内参尺寸不匹配")
    if np.mean(np.isfinite(frame.depth_m) & (frame.depth_m > 0)) < 0.05:
        raise ValueError("相机有效深度比例过低")
    clock, stamp = frame_clock(frame)
    if clock in SHARED:
        # RealSense global/system timestamps are milliseconds since the
        # host epoch. Reject resets or stale device frames even when newly
        # delivered to the host.
        expected_epoch = time.time() - (time.monotonic() - frame.monotonic)
        if abs(stamp - expected_epoch) > 2.0:
            raise ValueError("相机共享时间戳与主机时钟不一致")
    return clock, stamp


@dataclass(frozen=True)
class Pair:
    global_frame: object
    wrist_frame: object
    skew_s: float
    clock: str

    @property
    def wrist_modality(self):
        return (
            "IR2"
            if getattr(self.wrist_frame, "imager", "rgb").lower() == "ir2"
            else "RGB"
        )

    @property
    def monotonic(self):
        return min(self.global_frame.monotonic, self.wrist_frame.monotonic)

    def validate(self, now=None, require_shared_clock=False, max_skew=MAX_SKEW_S):
        now = time.monotonic() if now is None else now
        a, b = self.global_frame, self.wrist_frame
        if not a.serial or not b.serial or a.serial == b.serial:
            raise ValueError("全局与腕部必须使用不同序列号")
        ca, ta = validate_frame(a, a.serial, now)
        cb, tb = validate_frame(b, b.serial, now)
        basis = ca if ca == cb and ca in SHARED else "host_receipt"
        skew = abs(ta - tb) if basis in SHARED else abs(a.monotonic - b.monotonic)
        if (
            not np.isfinite(self.skew_s)
            or self.clock != basis
            or abs(self.skew_s - skew) > 1e-6
        ):
            raise ValueError("双相机时间信息不一致")
        if skew > max_skew:
            raise ValueError("双相机时间窗口超限")
        if require_shared_clock and basis not in SHARED:
            raise ValueError("双相机缺少共享时间域，无法确认曝光时间窗口")
        return self


def wrist_observation(frame, wrist_ir2=False):
    """Select the aligned wrist imager before checking timestamps or depth."""
    ir = getattr(frame, "right_ir", None)
    if wrist_ir2 and ir is not None:
        frame = ir
    if wrist_ir2 and getattr(frame, "imager", "rgb").lower() != "ir2":
        raise ValueError("腕部缺少对齐的 IR2 与深度画面")
    return frame


def pair_frames(
    a, b, global_serial, wrist_serial, now, max_skew=MAX_SKEW_S, *, wrist_ir2=False
):
    if global_serial == wrist_serial:
        raise ValueError("全局与腕部序列号必须不同")
    b = wrist_observation(b, wrist_ir2=wrist_ir2)
    ca, ta = validate_frame(a, global_serial, now)
    cb, tb = validate_frame(b, wrist_serial, now)
    basis = ca if ca == cb and ca in SHARED else "host_receipt"
    skew = abs(ta - tb) if basis in SHARED else abs(a.monotonic - b.monotonic)
    return Pair(a, b, skew, basis).validate(now, max_skew=max_skew)


class DualRGBD:
    """Bind independent backends by serial and return fresh, non-reused pairs.

    factory(role, serial) may return another backend with the RGBD interface.
    A backend failure invalidates both streams. Exit stops both workers.
    """

    def __init__(
        self,
        global_serial,
        wrist_serial,
        factory=None,
        max_skew=MAX_SKEW_S,
        wrist_ir2=False,
    ):
        if (
            not isinstance(global_serial, str)
            or not global_serial.strip()
            or not isinstance(wrist_serial, str)
            or not wrist_serial.strip()
            or global_serial == wrist_serial
        ):
            raise ValueError("需要两个不同的相机序列号")
        if not 0 < max_skew <= MAX_AGE_S:
            raise ValueError("无效双相机时间窗口")
        self.serials = (global_serial, wrist_serial)
        self.wrist_ir2 = wrist_ir2
        self.factory = factory or (
            lambda role, serial: (
                RGBD(serial, right_ir=True)
                if role == "wrist" and wrist_ir2
                else RGBD(serial)
            )
        )
        self.max_skew = max_skew
        self.buffers = [deque(maxlen=12), deque(maxlen=12)]
        self.condition = threading.Condition()
        self.stop = threading.Event()
        self.threads = []
        self.failure = None
        self.last = [float("-inf"), float("-inf")]

    def _capture(self, i):
        role = ("global", "wrist")[i]
        try:
            with self.factory(role, self.serials[i]) as camera:
                previous = None
                warm = 0
                while not self.stop.is_set():
                    frame = camera.read()
                    if role == "wrist":
                        frame = wrist_observation(frame, self.wrist_ir2)
                    validate_frame(frame, self.serials[i], time.monotonic())
                    stamps = (frame.color_timestamp_ms, frame.depth_timestamp_ms)
                    if previous and any(a <= b for a, b in zip(stamps, previous)):
                        raise ValueError(f"{role} 时间戳重复或倒退")
                    previous = stamps
                    warm += 1
                    if warm < 12:
                        continue
                    with self.condition:
                        self.buffers[i].append(frame)
                        self.condition.notify_all()
        except Exception as exc:  # noqa: BLE001 - propagate all backend failures to the reader
            with self.condition:
                self.failure = RuntimeError(
                    f"{role} 相机断流或无效，双摄数据已作废。{exc}"
                )
                self.stop.set()
                self.condition.notify_all()

    def __enter__(self):
        if self.threads or self.stop.is_set():
            raise RuntimeError("DualRGBD 实例不能重复启动")
        for i in range(2):
            t = threading.Thread(target=self._capture, args=(i,), daemon=True)
            self.threads.append(t)
            t.start()
        return self

    def read(self, timeout=3.0):
        if not self.threads or timeout <= 0:
            raise RuntimeError("请先启动双摄并提供有效超时")
        deadline = time.monotonic() + timeout
        with self.condition:
            while True:
                if self.failure:
                    raise self.failure
                if self.stop.is_set():
                    raise RuntimeError("双摄已停止")
                now = time.monotonic()
                candidates = []
                for a in self.buffers[0]:
                    if a.monotonic <= self.last[0]:
                        continue
                    for b in self.buffers[1]:
                        if b.monotonic <= self.last[1]:
                            continue
                        if not (
                            0 <= now - a.monotonic <= MAX_AGE_S
                            and 0 <= now - b.monotonic <= MAX_AGE_S
                        ):
                            continue
                        ca, ta = frame_clock(a)
                        cb, tb = frame_clock(b)
                        skew = (
                            abs(ta - tb)
                            if ca == cb and ca in SHARED
                            else abs(a.monotonic - b.monotonic)
                        )
                        if skew <= self.max_skew:
                            candidates.append(
                                (min(a.monotonic, b.monotonic), -skew, a, b)
                            )
                if candidates:
                    _, _, a, b = max(candidates, key=lambda p: p[:2])
                    pair = pair_frames(
                        a,
                        b,
                        *self.serials,
                        now,
                        self.max_skew,
                        wrist_ir2=self.wrist_ir2,
                    )
                    self.last = [
                        pair.global_frame.monotonic,
                        pair.wrist_frame.monotonic,
                    ]
                    return pair
                remaining = deadline - now
                if remaining <= 0:
                    raise TimeoutError("双摄没有满足新鲜度与时间窗口的新帧")
                self.condition.wait(min(remaining, 0.1))

    def __exit__(self, exc_type, exc, traceback):
        self.stop.set()
        with self.condition:
            self.condition.notify_all()
        for thread in self.threads:
            thread.join(timeout=6)
        if any(thread.is_alive() for thread in self.threads) and exc_type is None:
            raise RuntimeError("相机读取未及时结束")


# The canvas is shared by the local panel and the model service observation.
TILES = ((0, 48, 400, 348), (400, 48, 800, 348))


def tile_pixel(pair, x, y):
    """Map a canvas pixel back to a role and native image pixel."""
    for role, frame, (left, top, right, bottom) in zip(
        ("global", "wrist"), (pair.global_frame, pair.wrist_frame), TILES
    ):
        if left <= x < right and top <= y < bottom:
            h, w = frame.rgb.shape[:2]
            return (
                role,
                int((x - left) * w / (right - left)),
                int((y - top) * h / (bottom - top)),
            )
    return None


def pair_targets(pair):
    return red_targets(pair.global_frame), (
        [] if pair.wrist_modality == "IR2" else red_targets(pair.wrist_frame)
    )


def compose_pair(pair, targets=None, now=None):
    """Return one annotated RGB image and a camera-frame depth summary.

    Coordinates remain in each camera's optical frame. No wrist pose is
    inferred from a fixed transform.
    """
    pair.validate(now)
    frames = (pair.global_frame, pair.wrist_frame)
    if targets is None:
        targets = pair_targets(pair)
    if len(targets) != 2:
        raise ValueError("需要两个视角的候选列表")
    if pair.wrist_modality == "IR2":
        targets = (targets[0], [])
    image = Image.new("RGB", (800, 600), (12, 18, 25))
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype(str(Path(os.getenv("WINDIR", "C:/Windows")) / "Fonts" / "segoeui.ttf"), 16)
    except OSError:
        font = ImageFont.load_default()
    summary = [
        "Two RGB-D views. Coordinates are in each camera optical frame.",
        f"Pair skew {pair.skew_s * 1000:.1f} ms ({pair.clock}).",
    ]
    draw.text(
        (12, 3),
        f"GLOBAL RGB / WRIST {pair.wrist_modality}  |  {pair.skew_s * 1000:.1f} ms  {pair.clock}",
        fill=(100, 230, 216),
        font=font,
    )
    for role, frame, hits, rect in zip(
        ("GLOBAL RGB", f"WRIST {pair.wrist_modality}"), frames, targets, TILES
    ):
        left, top, right, bottom = rect
        tile = Image.fromarray(frame.rgb).resize((right - left, bottom - top))
        image.paste(tile, (left, top))
        draw.text((left + 12, 25), role, fill=(240, 245, 250), font=font)
        for hit in hits[:4]:
            u, v = hit.pixel
            x = left + u * (right - left) / frame.rgb.shape[1]
            y = top + v * (bottom - top) / frame.rgb.shape[0]
            draw.ellipse((x - 7, y - 7, x + 7, y + 7), outline=(100, 230, 216), width=2)
        valid = np.isfinite(frame.depth_m) & (frame.depth_m > 0)
        positions = [tuple(round(float(v), 3) for v in hit.xyz) for hit in hits[:4]]
        detail = (
            "red candidates disabled for IR2"
            if role == "WRIST IR2"
            else f"red candidates xyz m {positions}"
        )
        summary.append(f"{role}: valid depth {valid.mean():.0%}; {detail}.")
    draw.line((0, 360, 800, 360), fill=(70, 95, 112), width=2)
    draw.text(
        (12, 370),
        "Depth summary / camera optical coordinates (m)",
        fill=(100, 230, 216),
        font=font,
    )
    for i, line in enumerate(summary[2:]):
        draw.text(
            (12, 404 + i * 72), line.split(";")[0], fill=(240, 245, 250), font=font
        )
        hits = targets[i][:2]
        coords = (
            ", ".join(str(tuple(round(float(v), 3) for v in h.xyz)) for h in hits)
            or "none"
        )
        draw.text(
            (12, 430 + i * 72),
            (
                "IR2 intensity / depth only"
                if i == 1 and pair.wrist_modality == "IR2"
                else "Red candidates: " + coords
            ),
            fill=(160, 185, 205),
            font=font,
        )
    draw.text(
        (12, 566),
        "Wrist pose requires time-aligned joint state and hand-eye calibration.",
        fill=(160, 185, 205),
        font=font,
    )
    return image, " ".join(summary) + " Wrist pose is dynamic and uncalibrated."
