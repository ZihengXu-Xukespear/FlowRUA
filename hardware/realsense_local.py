"""Local RealSense enumeration and explicitly requested single RGB-D capture."""

import argparse
import importlib
import json
from pathlib import Path


def load_sdk():
    try:
        return importlib.import_module("pyrealsense2")
    except ImportError as exc:
        raise RuntimeError(
            "pyrealsense2 is unavailable in this Python environment"
        ) from exc


def info(device, rs):
    result = {}
    for key in (
        "name",
        "serial_number",
        "firmware_version",
        "usb_type_descriptor",
        "product_line",
    ):
        field = getattr(rs.camera_info, key, None)
        if field is not None and device.supports(field):
            result[key] = device.get_info(field)
    return result


def enumerate_devices(rs):
    # Querying devices does not start a stream.
    return [info(device, rs) for device in rs.context().query_devices()]


def is_standard_d435(device):
    """Match only the standard D435 names reported by the SDK."""
    return device.get("name", "").strip().upper() in {
        "REALSENSE D435",
        "INTEL REALSENSE D435",
    }


def select_d435(devices, serial):
    matches = [d for d in devices if d.get("serial_number") == serial]
    if len(matches) != 1 or not is_standard_d435(matches[0]):
        raise ValueError("Select the exact serial of a connected Intel RealSense D435")
    return matches[0]


def intrinsics(profile):
    v = profile.as_video_stream_profile().get_intrinsics()
    return {
        "width": v.width,
        "height": v.height,
        "fx": v.fx,
        "fy": v.fy,
        "ppx": v.ppx,
        "ppy": v.ppy,
        "distortion_model": str(v.model),
        "coefficients": list(v.coeffs),
    }


def frame_bytes(frame, bytes_per_pixel):
    data = memoryview(frame.get_data()).tobytes()
    expected = frame.get_width() * frame.get_height() * bytes_per_pixel
    if len(data) != expected:
        raise ValueError("Unexpected frame stride or size")
    return data


def capture(rs, serial, output):
    output = Path(output)
    if output.exists():
        raise ValueError("Output directory must not already exist")
    device = select_d435(enumerate_devices(rs), serial)
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device(serial)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
    started = False
    try:
        profile = pipeline.start(config)
        started = True
        depth_profile = profile.get_stream(rs.stream.depth)
        color_profile = profile.get_stream(rs.stream.color)
        extr = depth_profile.get_extrinsics_to(color_profile)
        scale = profile.get_device().first_depth_sensor().get_depth_scale()
        if scale <= 0:
            raise ValueError("Invalid depth scale")
        # Warm up exposure without retaining frames.
        for _ in range(15):
            pipeline.wait_for_frames(5000)
        frames = pipeline.wait_for_frames(5000)
        depth, color = frames.get_depth_frame(), frames.get_color_frame()
        if not depth or not color:
            raise ValueError("Missing depth or color frame")
        aligned = rs.align(rs.stream.color).process(frames).get_depth_frame()
        if not aligned:
            raise ValueError("Alignment returned no depth frame")
        if (aligned.get_width(), aligned.get_height()) != (
            color.get_width(),
            color.get_height(),
        ):
            raise ValueError("Aligned depth dimensions differ from color")
        metadata = {
            "device": device,
            "depth_scale_m_per_unit": scale,
            "depth_intrinsics": intrinsics(depth_profile),
            "color_intrinsics": intrinsics(color_profile),
            "aligned_depth_intrinsics": intrinsics(aligned.profile),
            "depth_to_color": {
                "rotation_column_major": list(extr.rotation),
                "translation_m": list(extr.translation),
            },
            "color_timestamp_ms": color.get_timestamp(),
            "depth_timestamp_ms": depth.get_timestamp(),
            "color_timestamp_domain": str(color.get_frame_timestamp_domain()),
            "depth_timestamp_domain": str(depth.get_frame_timestamp_domain()),
            "depth_encoding": "uint16 little-endian, row-major, units per depth_scale",
            "hand_eye_calibrated": False,
        }
        import sys

        if sys.byteorder != "little":
            raise ValueError("Only little-endian hosts supported")
        rgb = frame_bytes(color, 3)
        raw_depth = frame_bytes(depth, 2)
        aligned_depth = frame_bytes(aligned, 2)
        ppm = f"P6\n{color.get_width()} {color.get_height()}\n255\n".encode("ascii")
    finally:
        if started:
            pipeline.stop()
    # Exclusive directory creation prevents overwriting existing captures.
    output.mkdir(parents=True, exist_ok=False)
    (output / "color.ppm").write_bytes(ppm + rgb)
    (output / "depth_z16.bin").write_bytes(raw_depth)
    (output / "aligned_depth_z16.bin").write_bytes(aligned_depth)
    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return str(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="Enumerate devices without starting streams")
    snap = sub.add_parser("capture", help="Save one aligned RGB-D sample locally")
    snap.add_argument("--serial", required=True)
    snap.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        rs = load_sdk()
        if args.command == "list":
            print(json.dumps(enumerate_devices(rs), indent=2))
        else:
            print(capture(rs, args.serial, args.out))
    except (RuntimeError, ValueError, OSError) as exc:
        parser.exit(1, f"RealSense: {exc}\n")


if __name__ == "__main__":
    main()
