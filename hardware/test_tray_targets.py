"""Tests for color candidates with optical-frame depth. No camera required."""

import json
import unittest

import numpy as np

from rgbd_live import Frame, Intrinsics
from tray_targets import locate


def scene():
    rgb = np.full((480, 640, 3), [160, 150, 130], dtype=np.uint8)
    rgb[100:430, 80:410] = [83, 128, 143]  # pale blue tray
    rgb[300:370, 220:280] = [0, 68, 135]
    rgb[250:306, 200:250] = [155, 121, 22]
    depth = np.full((480, 640), 0.5, dtype=np.float32)
    return Frame(rgb, depth, 0, "synthetic", Intrinsics(640, 480, 600, 600, 320, 240))


class TrayTargetsTests(unittest.TestCase):
    def test_blocks_exclude_pale_tray(self):
        targets = locate(scene())
        self.assertEqual(set(targets), {"PICK_BLUE", "PICK_YELLOW"})
        self.assertEqual(targets["PICK_BLUE"]["box"], [220, 300, 278, 368])
        self.assertEqual(targets["PICK_YELLOW"]["box"], [200, 250, 248, 304])
        for target in targets.values():
            self.assertAlmostEqual(target["xyz_mm"][2], 500)
        json.dumps(targets)

    def test_missing_depth_removes_candidate(self):
        frame = scene()
        frame.depth_m[:] = 0
        self.assertEqual(locate(frame), {})

    def test_tray_alone_is_not_a_block(self):
        frame = scene()
        frame.rgb[250:380, 190:285] = [83, 128, 143]
        self.assertEqual(locate(frame), {})

    def test_warm_background_is_not_yellow_block(self):
        frame = scene()
        # A larger warm, low-saturation patch passes simple RGB ratios.
        frame.rgb[10:95, 150:290] = [145, 130, 80]
        self.assertEqual(locate(frame)["PICK_YELLOW"]["box"], [200, 250, 248, 304])
        frame.rgb[250:306, 200:250] = [83, 128, 143]
        self.assertNotIn("PICK_YELLOW", locate(frame))

    def test_invalid_area(self):
        with self.assertRaises(ValueError):
            locate(scene(), min_area=0)


if __name__ == "__main__":
    unittest.main()
