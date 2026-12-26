"""Synthetic wrist transforms and clock checks. No hardware is accessed."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from extrinsics import write_calibration
from test_extrinsics import synthetic
from wrist_extrinsics import (
    calibration_template,
    compose,
    composition_template,
    interpolate,
    validate_calibration,
    write_new,
)


def calibrated(folder):
    fixed, rotation, _ = synthetic()
    data = calibration_template()
    data["serial"] = fixed["serial"]
    translation = np.array([0.03, 0.01, 0.07])
    for label in ("fit", "check"):
        data[label] = [
            {
                "camera_xyz": row["camera_xyz"],
                "flange_xyz": (
                    rotation @ np.array(row["camera_xyz"]) + translation
                ).tolist(),
            }
            for row in fixed[label]
        ]
    source, dest = Path(folder) / "points.json", Path(folder) / "wrist.json"
    source.write_text(json.dumps(data), encoding="utf-8")
    return write_calibration(source, dest, wrist=True)


def packet():
    p = composition_template()
    p.update(now_s=10.10, clock="test-clock", pose_verification="offline-fixture")
    p["camera"].update(serial="123456789", clock="test-clock", timestamp_s=10.05)
    a, b = np.eye(4), np.eye(4)
    b[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    b[0, 3] = 0.1
    for row, stamp, matrix in zip(p["poses"], (10.0, 10.1), (a, b)):
        row.update(
            clock="test-clock", timestamp_s=stamp, T_base_from_flange=matrix.tolist()
        )
    return p


class WristTests(unittest.TestCase):
    def test_calibration_and_composition(self):
        with tempfile.TemporaryDirectory() as folder:
            cal = calibrated(folder)
            self.assertEqual(cal["schema"], "piper.wrist_camera_extrinsics.v1")
            result = compose(cal, packet())
            c = np.sqrt(0.5)
            expected = np.array(
                [[c, -c, 0, 0.05], [c, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
            )
            np.testing.assert_allclose(
                result["T_base_from_camera"],
                expected @ np.array(cal["T_flange_from_camera"]),
                atol=1e-10,
            )
            self.assertEqual(result["pose_bracket_s"], [10.0, 10.1])

    def test_exact_pose_and_half_turn(self):
        with tempfile.TemporaryDirectory() as folder:
            cal = calibrated(folder)
            p = packet()
            p["camera"]["timestamp_s"] = 10.0
            result = compose(cal, p)
            np.testing.assert_allclose(
                result["T_base_from_camera"], cal["T_flange_from_camera"]
            )
        a, b = np.eye(4), np.diag([-1.0, -1.0, 1.0, 1.0])
        halfway = interpolate(a, b, 0.5)
        np.testing.assert_allclose(
            halfway[:3, :3].T @ halfway[:3, :3], np.eye(3), atol=1e-12
        )
        np.testing.assert_allclose(halfway @ halfway, b, atol=1e-12)

    def test_invalid_frames_clocks_and_times(self):
        with tempfile.TemporaryDirectory() as folder:
            cal = calibrated(folder)
            for change in (
                lambda p: p["camera"].update(serial="wrong"),
                lambda p: p["camera"].update(camera_frame="depth"),
                lambda p: p["camera"].update(clock="another-clock"),
                lambda p: p["poses"][0].update(parent_frame="world"),
                lambda p: p["poses"][0].update(child_frame="tool"),
                lambda p: p["poses"][0].update(units="mm"),
                lambda p: p.update(now_s=11.0),
                lambda p: p.update(now_s=10.01),
                lambda p: p["camera"].update(timestamp_s=10.15),
                lambda p: p["poses"][1].update(timestamp_s=10.2),
                lambda p: p["poses"][1].update(timestamp_s=10.0),
                lambda p: p.update(pose_verification=""),
                lambda p: p["poses"][0].update(
                    T_base_from_flange=np.zeros((4, 4)).tolist()
                ),
            ):
                p = packet()
                change(p)
                with self.assertRaises(ValueError):
                    compose(cal, p)

    def test_reject_fixed_or_untrusted_calibration(self):
        with tempfile.TemporaryDirectory() as folder:
            cal = calibrated(folder)
            for key, value in (
                ("schema", "piper.fixed_camera_extrinsics.v1"),
                ("source_sha256", ""),
                ("mount", "fixed_eye_to_hand"),
                ("T_flange_from_camera", np.diag([-1, 1, 1, 1]).tolist()),
            ):
                modified = dict(cal)
                modified[key] = value
                with self.assertRaises(ValueError):
                    validate_calibration(modified)
            modified = dict(cal, check=dict(cal["check"], rms_m=0.1))
            with self.assertRaises(ValueError):
                validate_calibration(modified)

    def test_reject_extrapolation_and_large_gap(self):
        with tempfile.TemporaryDirectory() as folder:
            cal = calibrated(folder)
            p = packet()
            p["now_s"] = 10.2
            p["poses"][1]["timestamp_s"] = 10.2
            with self.assertRaisesRegex(ValueError, "gap"):
                compose(cal, p)
            p["camera"]["timestamp_s"] = 9.99
            with self.assertRaisesRegex(ValueError, "bracketed"):
                compose(cal, p)

    def test_invalid_calibration_and_exclusive_output(self):
        with tempfile.TemporaryDirectory() as folder:
            src, dest = Path(folder) / "points.json", Path(folder) / "result.json"
            src.write_text(json.dumps(calibration_template()), encoding="utf-8")
            with self.assertRaises(ValueError):
                write_calibration(src, dest, wrist=True)
            self.assertFalse(dest.exists())
            write_new(dest, {"test": 1})
            with self.assertRaises(FileExistsError):
                write_new(dest, {"test": 2})
            self.assertEqual(json.loads(dest.read_text()), {"test": 1})


if __name__ == "__main__":
    unittest.main()
