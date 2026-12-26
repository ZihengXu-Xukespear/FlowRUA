"""Synthetic tests for RGB-D geometry and stream lifetime. No device required."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from rgbd_live import RGBD, Frame, Intrinsics, red_targets


def synthetic():
    rgb = np.zeros((24, 32, 3), dtype=np.uint8)
    rgb[5:15, 8:20, 0] = 220
    depth = np.full((24, 32), 0.5, dtype=np.float32)
    intr = Intrinsics(32, 24, 100.0, 100.0, 16.0, 12.0)
    return Frame(rgb, depth, 10.0, "test", intr)


class GeometryTests(unittest.TestCase):
    def test_optical_coordinates_and_median(self):
        frame = synthetic()
        frame.depth_m[10, 20] = 0
        frame.depth_m[11, 19] = np.nan
        np.testing.assert_allclose(frame.point(20, 10), [0.02, -0.01, 0.5])

    def test_invalid_and_discontinuous_depth(self):
        frame = synthetic()
        for u, v in [(-1, 0), (32, 4), (0, 24), (float("nan"), 0)]:
            self.assertIsNone(frame.point(u, v))
        frame.depth_m[:] = 0
        self.assertIsNone(frame.point(10, 10))
        frame.depth_m[:, :16] = 0.4
        frame.depth_m[:, 16:] = 0.8
        self.assertIsNone(frame.point(16, 10))
        self.assertIsNotNone(frame.point(16, 10, radius=0))

    def test_red_components_require_depth(self):
        frame = synthetic()
        targets = red_targets(frame, min_area=50)
        self.assertEqual(len(targets), 1)
        self.assertAlmostEqual(targets[0].xyz[2], 0.5)
        frame.depth_m[:] = np.inf
        self.assertEqual(red_targets(frame, min_area=50), [])

    def test_invalid_intrinsics(self):
        intr = Intrinsics(32, 24, 0, 100, 16, 12)
        self.assertIsNone(intr.deproject(10, 10, 0.5))
        intr = Intrinsics(32, 24, 100, 100, 16, 12, "unknown")
        self.assertIsNone(intr.deproject(10, 10, 0.5))


class FakeFrame:
    def __init__(self, data):
        self.data = data
        self.profile = self

    def get_data(self):
        return self.data

    def get_timestamp(self):
        return 123.0

    def as_video_stream_profile(self):
        return self

    def get_intrinsics(self):
        return SimpleNamespace(
            width=32,
            height=24,
            fx=100,
            fy=100,
            ppx=16,
            ppy=12,
            model="none",
            coeffs=[0] * 5,
        )


class FakeSDK:
    camera_info = SimpleNamespace(serial_number="serial_number")
    stream = SimpleNamespace(depth="depth", color="color")
    format = SimpleNamespace(z16="z16", rgb8="rgb8")

    def __init__(self):
        self.stopped = False
        self.serial = "123"
        self.rgb = np.zeros((24, 32, 3), dtype=np.uint8)
        self.depth = np.full((24, 32), 500, dtype=np.uint16)
        self.calls = []

    def pipeline(self):
        return self

    def config(self):
        return SimpleNamespace(
            enable_device=lambda s: self.calls.append(s),
            enable_stream=lambda *args: self.calls.append(args),
        )

    def start(self, config):
        return self

    def get_device(self):
        return self

    def get_info(self, field):
        if field != self.camera_info.serial_number:
            raise ValueError(field)
        return self.serial

    def first_depth_sensor(self):
        return self

    def get_depth_scale(self):
        return 0.001

    def align(self, stream):
        return SimpleNamespace(process=lambda frames: frames)

    def wait_for_frames(self, timeout):
        return SimpleNamespace(
            get_depth_frame=lambda: FakeFrame(self.depth),
            get_color_frame=lambda: FakeFrame(self.rgb),
        )

    def stop(self):
        self.stopped = True


class StreamTests(unittest.TestCase):
    def test_started_device_serial_mismatch_stops_pipeline(self):
        sdk = FakeSDK()
        sdk.serial = "456"
        devices = [{"name": "RealSense D435", "serial_number": "123"}]
        with (
            patch("rgbd_live.load_sdk", return_value=sdk),
            patch("rgbd_live.enumerate_devices", return_value=devices),
            self.assertRaisesRegex(RuntimeError, "Unexpected camera serial"),
            RGBD("123"),
        ):
            pass
        self.assertTrue(sdk.stopped)

    def test_alignment_scale_copy_and_stop(self):
        sdk = FakeSDK()
        devices = [{"name": "RealSense D435", "serial_number": "123"}]
        with (
            patch("rgbd_live.load_sdk", return_value=sdk),
            patch("rgbd_live.enumerate_devices", return_value=devices),
        ):
            with RGBD() as camera:
                frame = camera.read()
                sdk.rgb[:] = 255
                sdk.depth[:] = 800
                self.assertEqual(frame.serial, "123")
                self.assertEqual(frame.rgb.dtype, np.uint8)
                self.assertEqual(frame.depth_m.dtype, np.float32)
                self.assertEqual(frame.rgb.max(), 0)
                self.assertAlmostEqual(float(frame.depth_m[0, 0]), 0.5)
                self.assertAlmostEqual(
                    float(camera.read().depth_m[0, 0]), 0.8, places=6
                )
            self.assertTrue(sdk.stopped)
            with self.assertRaises(RuntimeError):
                camera.read()

    def test_ambiguous_or_wrong_device_rejected(self):
        devices = [
            {"name": "Intel RealSense D435", "serial_number": s} for s in ("123", "456")
        ]
        with (
            patch("rgbd_live.load_sdk", return_value=FakeSDK()),
            patch("rgbd_live.enumerate_devices", return_value=devices),
        ):
            with self.assertRaises(RuntimeError), RGBD():
                pass
            with self.assertRaises(ValueError), RGBD("unknown"):
                pass


if __name__ == "__main__":
    unittest.main()
