"""Acquire a short local two-device sample for role assignment. Never open CAN."""

import argparse
import json
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from PIL import Image

from realsense_local import enumerate_devices, load_sdk


def probe(preview=None):
    rs = load_sdk()
    inventory = enumerate_devices(rs)
    serials = [
        d["serial_number"]
        for d in inventory
        if d.get("name", "").upper() in {"REALSENSE D435", "INTEL REALSENSE D435"}
    ]
    if not serials:
        raise RuntimeError("No D435 recognized")
    with ExitStack() as stack:
        streams = []
        for serial in sorted(serials):
            cfg = rs.config()
            cfg.enable_device(serial)
            cfg.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
            cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
            pipe = rs.pipeline()
            profile = pipe.start(cfg)
            stack.callback(pipe.stop)
            device = profile.get_device()
            assert device.get_info(rs.camera_info.serial_number) == serial
            streams.append(
                (
                    serial,
                    pipe,
                    rs.align(rs.stream.color),
                    device.first_depth_sensor().get_depth_scale(),
                )
            )
        times = {s: [] for s, *_ in streams}
        info = {}
        imgs = []
        for n in range(45):
            for serial, pipe, align, scale in streams:
                f = pipe.wait_for_frames(5000)
                frames = align.process(f)
                c, z = frames.get_color_frame(), frames.get_depth_frame()
                if not c or not z:
                    continue
                if n >= 8:
                    times[serial].append(time.monotonic())
                if n == 44:
                    a = np.asanyarray(c.get_data()).copy()
                    d = np.asanyarray(z.get_data()) * scale
                    dt = times[serial][-1] - times[serial][0]
                    info[serial] = {
                        "rgb": list(a.shape),
                        "depth": list(d.shape),
                        "pairs": len(times[serial]),
                        "rate": round((len(times[serial]) - 1) / dt, 2),
                        "valid_depth_pct": round(100 * float(np.mean(d > 0)), 1),
                        "center_m": round(float(np.median(d[215:265, 295:345])), 3),
                        "domain": str(c.get_frame_timestamp_domain()),
                        "depth_domain": str(z.get_frame_timestamp_domain()),
                        "frame_id": c.get_frame_number(),
                    }
                    imgs.append(a)
        if preview and imgs:
            Image.fromarray(np.hstack(imgs)).save(preview, quality=86)
        print(json.dumps(info, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", type=Path)
    probe(parser.parse_args().runtime)
