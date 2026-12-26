"""Synthetic rigid registration tests. Coordinates are not a real calibration."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from extrinsics import calibrate, template, write_calibration


def synthetic():
    camera = np.array(
        [
            [-0.12, -0.09, 0.55],
            [0.12, -0.09, 0.58],
            [-0.12, 0.10, 0.62],
            [0.12, 0.10, 0.54],
            [0.01, -0.07, 0.70],
            [-0.05, 0.04, 0.75],
            [0.08, -0.02, 0.65],
            [-0.07, 0.12, 0.69],
            [0.03, 0.03, 0.52],
        ]
    )
    # A proper rotation and translation, deliberately synthetic.
    rotation = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    translation = np.array([0.24, 0.61, 0.17])
    base = camera @ rotation.T + translation
    data = template()
    data["serial"] = "123456789"
    rows = [
        {"camera_xyz": c.tolist(), "base_xyz": b.tolist()} for c, b in zip(camera, base)
    ]
    data["fit"], data["check"] = rows[:6], rows[6:]
    return data, rotation, translation


class CalibrationTests(unittest.TestCase):
    def test_exact_transform_and_independent_check(self):
        data, rotation, translation = synthetic()
        result = calibrate(data)
        transform = np.array(result["T_base_from_camera"])
        np.testing.assert_allclose(transform[:3, :3], rotation, atol=1e-10)
        np.testing.assert_allclose(transform[:3, 3], translation, atol=1e-10)
        np.testing.assert_allclose(transform[3], [0, 0, 0, 1])
        self.assertLess(result["check"]["max_m"], 1e-10)

    def test_invalid_inputs_and_units(self):
        for field, value in (
            ("serial", None),
            ("units", "mm"),
            ("mount", "eye_in_hand"),
            ("camera_frame", "world"),
        ):
            data, _, _ = synthetic()
            data[field] = value
            with self.assertRaises(ValueError):
                calibrate(data)
        data, _, _ = synthetic()
        data["fit"][0]["base_xyz"] = [100, 200, 300]
        with self.assertRaises(ValueError):
            calibrate(data)
        with self.assertRaises(ValueError):
            calibrate(template())

    def test_degenerate_points(self):
        data, _, _ = synthetic()
        for i, row in enumerate(data["fit"]):
            row["camera_xyz"] = [i * 0.03, 0.0, 0.5]
            row["base_xyz"] = [i * 0.03, 0.1, 0.2]
        with self.assertRaisesRegex(ValueError, "collinear"):
            calibrate(data)

    def test_independent_check_must_not_overlap_or_disagree(self):
        data, _, _ = synthetic()
        data["check"][0] = data["fit"][0].copy()
        with self.assertRaises(ValueError):
            calibrate(data)
        data, _, _ = synthetic()
        for row in data["check"]:
            row["base_xyz"][0] += 0.025
        with self.assertRaises(ValueError):
            calibrate(data)

    def test_reflection_rejected(self):
        data, _, _ = synthetic()
        for row in data["fit"] + data["check"]:
            row["base_xyz"][0] *= -1
        with self.assertRaises(ValueError):
            calibrate(data)

    def test_failed_write_has_no_output_and_existing_file_is_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            src, dst = Path(folder) / "points.json", Path(folder) / "transform.json"
            src.write_text(json.dumps(template()), encoding="utf-8")
            with self.assertRaises(ValueError):
                write_calibration(src, dst)
            self.assertFalse(dst.exists())
            src.write_text(json.dumps(synthetic()[0]), encoding="utf-8")
            write_calibration(src, dst)
            saved = dst.read_bytes()
            with self.assertRaises(FileExistsError):
                write_calibration(src, dst)
            self.assertEqual(dst.read_bytes(), saved)
            self.assertIn("source_sha256", json.loads(saved))


if __name__ == "__main__":
    unittest.main()
