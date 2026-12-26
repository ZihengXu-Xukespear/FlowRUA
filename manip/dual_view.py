"""Base-aligned right-side and flange-mounted RGB-D renderers for simulated PiPER only."""

import sys
import time
from pathlib import Path

import numpy as np
from PIL import ImageOps

from view import View

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hardware"))
from dual_rgbd import compose_pair, pair_frames
from rgbd_live import Frame, Intrinsics

WIDTH, HEIGHT = 640, 480
# PiPER's forward reach is +X, its left side is +Y. Mounts are design assumptions.
# Positions, optical targets, up axes and vertical field of view (in degrees).
MOUNTS = {
    "global": ((0.0, -0.30, 0.50), (0.364, -0.018, 0.125), (0, 0, 1), 53.0),
    "wrist": ((-0.098, 0, -0.029), (0, 0, 0.141), (-1, 0, 0), 55.0),
}


def attach_cameras(spec):
    for name, (eye, aim, up, fovy) in MOUNTS.items():
        back = np.subtract(eye, aim)
        back /= np.linalg.norm(back)
        right = np.cross(up, back)
        right /= np.linalg.norm(right)
        axes = np.r_[right, np.cross(back, right)]
        parent = spec.worldbody if name == "global" else spec.body("link6")
        parent.add_camera(name=name, pos=eye, xyaxes=axes, fovy=fovy, ipd=0.0)


class DualView(View):
    def __init__(self, model):
        super().__init__(model, WIDTH, HEIGHT)
        self.intrinsics = {}
        for name in MOUNTS:
            f = HEIGHT / (
                2 * np.tan(np.deg2rad(model.cam_fovy[model.cam(name).id]) / 2)
            )
            self.intrinsics[name] = Intrinsics(
                WIDTH, HEIGHT, f, f, (WIDTH - 1) / 2, (HEIGHT - 1) / 2
            )
        self.last_metadata = None

    def capture(self, data):
        # Both render passes see the same immutable simulation time, even if rendering
        # sequentially takes longer than a control tick on a CPU-only computer.
        before = float(data.time)
        renders = {}
        for name in MOUNTS:
            self.renderer.update_scene(data, camera=name)
            rgb = self.renderer.render().copy()
            self.renderer.enable_depth_rendering()
            try:
                depth = self.renderer.render().copy()
            finally:
                self.renderer.disable_depth_rendering()
            depth[(depth > 3.0) | ~np.isfinite(depth)] = 0
            renders[name] = (rgb, depth)
        if float(data.time) != before:
            raise RuntimeError("World advanced between RGB-D captures")
        now = time.monotonic()
        ts = time.time() * 1000
        frames = [
            Frame(
                *renders[n],
                now,
                "sim-" + n,
                self.intrinsics[n],
                ts,
                ts,
                "system_time",
                "system_time",
            )
            for n in MOUNTS
        ]
        return pair_frames(*frames, "sim-global", "sim-wrist", now).validate(
            require_shared_clock=True
        )

    def frame(self, data):
        pair = self.capture(data)
        img, summary = compose_pair(pair)
        self.last_metadata = {
            "description": summary,
            "sim_time_s": float(data.time),
            "skew_s": pair.skew_s,
            "extrinsics": {
                n: {
                    "pos": data.cam(n).xpos.tolist(),
                    "rotation": data.cam(n).xmat.reshape(3, 3).tolist(),
                }
                for n in MOUNTS
            },
        }
        return ImageOps.pad(img, (800, 500), color=(12, 18, 25))
