"""Synthetic dual-camera tests. No devices, network or CAN are opened."""

import time
import unittest
from unittest.mock import patch

import numpy as np
from dual_rgbd import (
    DualRGBD,
    Pair,
    compose_pair,
    pair_frames,
    pair_targets,
    tile_pixel,
    wrist_observation,
)
from rgbd_live import Frame, Intrinsics


def frame(serial, stamp=None, domain="timestamp_domain.global_time", mono=None):
    mono = time.monotonic() if mono is None else mono
    stamp = time.time() * 1000 if stamp is None else stamp
    rgb = np.zeros((24, 32, 3), np.uint8)
    rgb[5:15, 8:20, 0] = 220
    return Frame(
        rgb,
        np.full((24, 32), 0.5, np.float32),
        mono,
        serial,
        Intrinsics(32, 24, 100, 100, 16, 12),
        stamp,
        stamp,
        domain,
        domain,
    )


class DualGeometryTests(unittest.TestCase):
    def test_ir_selected_before_depth_and_clock_validation(self):
        stamp = time.time() * 1000
        global_frame = frame("A", stamp)
        rgb = frame("B", stamp + 300)
        ir = frame("B", stamp + 10)
        ir.imager = "ir2"
        ir.rgb[:] = 90
        ir.depth_m[:] = 0.8
        rgb.right_ir = ir
        pair = pair_frames(
            global_frame, rgb, "A", "B", time.monotonic(), wrist_ir2=True
        )
        self.assertIs(pair.wrist_frame, ir)
        self.assertEqual(pair.wrist_modality, "IR2")
        self.assertAlmostEqual(pair.skew_s, 0.01, places=5)
        np.testing.assert_allclose(pair.wrist_frame.point(16, 12), [0, 0, 0.8])
        with patch("dual_rgbd.red_targets", return_value=["global"]) as detect:
            self.assertEqual(pair_targets(pair), (["global"], []))
            detect.assert_called_once_with(global_frame)
        _, description = compose_pair(pair, ([], ["ignored"]))
        self.assertIn("WRIST IR2", description)
        self.assertIn("red candidates disabled", description)
        with self.assertRaises(ValueError):
            pair_frames(global_frame, rgb, "A", "B", time.monotonic())
        ir.depth_m[:] = 0
        with self.assertRaises(ValueError):
            pair_frames(global_frame, rgb, "A", "B", time.monotonic(), wrist_ir2=True)

    def test_rgb_compatibility_and_required_ir(self):
        stamp = time.time() * 1000
        a, b = frame("A", stamp), frame("B", stamp)
        ir = frame("B", stamp)
        ir.imager = "ir2"
        b.right_ir = ir
        pair = pair_frames(a, b, "A", "B", time.monotonic())
        self.assertIs(pair.wrist_frame, b)
        self.assertEqual(pair.wrist_modality, "RGB")
        self.assertIs(wrist_observation(b, wrist_ir2=True), ir)
        with self.assertRaises(ValueError):
            wrist_observation(a, wrist_ir2=True)
        with patch("dual_rgbd.RGBD") as backend:
            DualRGBD("A", "B").factory("global", "A")
            DualRGBD("A", "B", wrist_ir2=True).factory("wrist", "B")
            DualRGBD("A", "B").factory("wrist", "B")
            self.assertEqual(backend.call_args_list[0].args, ("A",))
            self.assertEqual(backend.call_args_list[1].kwargs, {"right_ir": True})
            self.assertEqual(backend.call_args_list[2].args, ("B",))

    def test_shared_clock_and_image(self):
        stamp = time.time() * 1000
        a, b = frame("A", stamp), frame("B", stamp + 15)
        pair = pair_frames(a, b, "A", "B", time.monotonic())
        self.assertAlmostEqual(pair.skew_s, 0.015, places=5)
        pair.validate(require_shared_clock=True)
        image, description = compose_pair(pair)
        self.assertEqual(image.size, (800, 600))
        self.assertIn("GLOBAL", description)
        self.assertIn("WRIST", description)
        self.assertEqual(tile_pixel(pair, 600, 198), ("wrist", 16, 12))
        self.assertEqual(tile_pixel(pair, 200, 198), ("global", 16, 12))
        self.assertIsNone(tile_pixel(pair, 100, 400))

    def test_mismatch_age_and_time_window(self):
        a, b = frame("A"), frame("B")
        with self.assertRaises(ValueError):
            pair_frames(a, b, "B", "A", time.monotonic())
        with self.assertRaises(ValueError):
            pair_frames(a, b, "A", "A", time.monotonic())
        b.color_timestamp_ms += 200
        b.depth_timestamp_ms += 200
        with self.assertRaises(ValueError):
            pair_frames(a, b, "A", "B", time.monotonic())
        b = frame("B", mono=time.monotonic() - 1)
        with self.assertRaises(ValueError):
            pair_frames(a, b, "A", "B", time.monotonic())

    def test_no_shared_clock_preview_only(self):
        a, b = frame("A", 1000, "hardware_clock"), frame("B", 2000, "hardware_clock")
        pair = pair_frames(a, b, "A", "B", time.monotonic())
        self.assertEqual(pair.clock, "host_receipt")
        with self.assertRaisesRegex(ValueError, "共享时间域"):
            pair.validate(require_shared_clock=True)
        a.depth_timestamp_domain = "global_time"
        with self.assertRaises(ValueError):
            pair_frames(a, b, "A", "B", time.monotonic())

    def test_invalid_depth_clock_and_forged_pair(self):
        a, b = frame("A"), frame("B")
        b.depth_m[:] = 0
        with self.assertRaises(ValueError):
            pair_frames(a, b, "A", "B", time.monotonic())
        b = frame("B", 100)
        with self.assertRaises(ValueError):
            pair_frames(a, b, "A", "B", time.monotonic())
        b = frame("B")
        with self.assertRaises(ValueError):
            Pair(a, b, float("nan"), "global_time").validate()


class FakeCamera:
    def __init__(self, serial, closed, wrong=False):
        self.serial, self.closed, self.wrong = serial, closed, wrong

    def __enter__(self):
        return self

    def read(self):
        time.sleep(0.005)
        return frame("wrong" if self.wrong else self.serial)

    def __exit__(self, *args):
        self.closed.append(self.serial)


class DualStreamTests(unittest.TestCase):
    def test_streams_bound_and_never_reuse_frames(self):
        closed = []
        factory = lambda role, serial: FakeCamera(serial, closed)
        with DualRGBD("A", "B", factory=factory) as cameras:
            a = cameras.read()
            b = cameras.read()
            self.assertEqual((a.global_frame.serial, a.wrist_frame.serial), ("A", "B"))
            self.assertGreater(b.global_frame.monotonic, a.global_frame.monotonic)
            self.assertGreater(b.wrist_frame.monotonic, a.wrist_frame.monotonic)
        self.assertCountEqual(closed, ["A", "B"])

    def test_mismatch_invalidates_both_streams(self):
        closed = []
        factory = lambda role, serial: FakeCamera(serial, closed, wrong=role == "wrist")
        with (
            DualRGBD("A", "B", factory=factory) as cameras,
            self.assertRaisesRegex(RuntimeError, "wrist"),
        ):
            cameras.read()
        self.assertCountEqual(closed, ["A", "B"])

    def test_explicit_distinct_serials(self):
        for a, b in ((None, "B"), ("A", ""), ("A", "A")):
            with self.assertRaises(ValueError):
                DualRGBD(a, b)

    def test_panel_selects_wrist_and_remote_requires_shared_clock(self):
        from panel import Panel
        from station import observation_pair, options

        a, b = frame("A"), frame("B")
        b.depth_m[:] = 0.8
        pair = pair_frames(a, b, "A", "B", time.monotonic())
        panel = Panel(False, "中文")
        panel.accept({"kind": "pair", "pair": pair, "targets": ([], [])})
        np.testing.assert_allclose(
            panel.point(16, 12, role="wrist"), [0, 0, 0.8], atol=1e-6
        )
        self.assertIn("0.800000", panel.selection())
        self.assertEqual(panel.render().size, (1120, 744))
        image, text = observation_pair(pair, ([], []))
        self.assertEqual(image.size, (800, 600))
        self.assertIn("GLOBAL", text)
        a, b = frame("A", 1000, "hardware_clock"), frame("B", 1000, "hardware_clock")
        pair = pair_frames(a, b, "A", "B", time.monotonic())
        with self.assertRaises(ValueError):
            observation_pair(pair, ([], []))
        self.assertIsNone(options([]).global_serial)
        self.assertEqual(
            options(["--global-serial", "A", "--wrist-serial", "B"]).wrist_serial, "B"
        )
        for args in (
            ["--global-serial", "A"],
            ["--global-serial", "A", "--wrist-serial", "A"],
            ["--serial", "A", "--global-serial", "A", "--wrist-serial", "B"],
        ):
            with self.assertRaises(SystemExit):
                options(args)


if __name__ == "__main__":
    unittest.main()
