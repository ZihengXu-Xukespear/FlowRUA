import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

from realsense_local import capture, enumerate_devices, is_standard_d435, select_d435


class Device:
    values: ClassVar[dict[str, str]] = {
        "name": "Intel RealSense D435",
        "serial_number": "1234",
        "firmware_version": "test",
        "usb_type_descriptor": "3.2",
        "product_line": "D400",
    }

    def supports(self, field):
        return field in self.values

    def get_info(self, field):
        return self.values[field]


class FakeSDK:
    camera_info = SimpleNamespace(**{key: key for key in Device.values})
    stream = SimpleNamespace(depth="depth", color="color")
    format = SimpleNamespace(z16="z16", rgb8="rgb8")

    def context(self):
        return SimpleNamespace(query_devices=lambda: [Device()])


class Frame:
    def __init__(self, size):
        self.size = size
        self.profile = self

    def get_data(self):
        return bytes([42] * (2 * 2 * self.size))

    def get_width(self):
        return 2

    def get_height(self):
        return 2

    def get_timestamp(self):
        return 123.5

    def get_frame_timestamp_domain(self):
        return "hardware_clock"

    def as_video_stream_profile(self):
        return self

    def get_intrinsics(self):
        return SimpleNamespace(
            width=2,
            height=2,
            fx=1.0,
            fy=1.0,
            ppx=1.0,
            ppy=1.0,
            model="none",
            coeffs=[0.0] * 5,
        )

    def get_extrinsics_to(self, other):
        return SimpleNamespace(
            rotation=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            translation=[0.0] * 3,
        )


class Pipeline:
    def __init__(self, fail=False):
        self.stopped = False
        self.fail = fail

    def start(self, config):
        return self

    def get_stream(self, stream):
        return Frame(2 if stream == "depth" else 3)

    def get_device(self):
        return self

    def first_depth_sensor(self):
        return self

    def get_depth_scale(self):
        return 0.001

    def wait_for_frames(self, timeout):
        if self.fail:
            raise RuntimeError("timeout")
        return SimpleNamespace(
            get_depth_frame=lambda: Frame(2), get_color_frame=lambda: Frame(3)
        )

    def stop(self):
        self.stopped = True


class CaptureSDK(FakeSDK):
    def __init__(self, fail=False):
        self.pipe = Pipeline(fail)
        self.calls = []

    def pipeline(self):
        return self.pipe

    def config(self):
        return SimpleNamespace(
            enable_device=lambda serial: self.calls.append(serial),
            enable_stream=lambda *args: self.calls.append(args),
        )

    def align(self, stream):
        return SimpleNamespace(process=lambda frames: frames)


class RealSenseTests(unittest.TestCase):
    def test_standard_names_and_variants(self):
        for name in ("RealSense D435", " Intel RealSense D435 ", "realsense d435"):
            with self.subTest(name=name):
                device = {"name": name, "serial_number": "1234"}
                self.assertTrue(is_standard_d435(device))
                self.assertEqual(select_d435([device], "1234"), device)
        for name in (
            "RealSense D435i",
            "Intel RealSense D435f",
            "RealSense D435if",
            "RealSense D415",
            "D435",
            "RealSense D435 extra",
            "",
        ):
            with self.subTest(name=name):
                device = {"name": name, "serial_number": "1234"}
                self.assertFalse(is_standard_d435(device))
                with self.assertRaises(ValueError):
                    select_d435([device], "1234")
        with self.assertRaises(ValueError):
            select_d435(
                [
                    {"name": "RealSense D435", "serial_number": "1234"},
                    {"name": "Intel RealSense D435", "serial_number": "1234"},
                ],
                "1234",
            )

    def test_enumeration_and_exact_selection(self):
        devices = enumerate_devices(FakeSDK())
        self.assertEqual(select_d435(devices, "1234")["name"], "Intel RealSense D435")
        for entries, serial in (
            (devices, "wrong"),
            (devices * 2, "1234"),
            ([{"name": "Intel RealSense D435i", "serial_number": "1234"}], "1234"),
        ):
            with self.assertRaises(ValueError):
                select_d435(entries, serial)

    def test_capture_local_files_and_stop(self):
        rs = CaptureSDK()
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "sample"
            capture(rs, "1234", out)
            self.assertTrue(rs.pipe.stopped)
            self.assertEqual((out / "color.ppm").read_bytes()[:11], b"P6\n2 2\n255\n")
            self.assertEqual((out / "aligned_depth_z16.bin").stat().st_size, 8)
            meta = json.loads((out / "metadata.json").read_text())
            self.assertEqual(meta["depth_scale_m_per_unit"], 0.001)
            self.assertFalse(meta["hand_eye_calibrated"])
            with self.assertRaises(ValueError):
                capture(rs, "1234", out)

    def test_failure_stops_pipeline_without_output(self):
        rs = CaptureSDK(fail=True)
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "sample"
            with self.assertRaises(RuntimeError):
                capture(rs, "1234", out)
            self.assertTrue(rs.pipe.stopped)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
