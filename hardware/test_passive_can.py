import math
import struct
import tempfile
import unittest
from pathlib import Path

from passive_can import FRAME, REQUIRED, Feedback, validate_link


def frame(can_id, data=b"\0" * 8, length=8):
    return FRAME.pack(can_id, length, data)


def complete(gripper=b"\0" * 8):
    result = Feedback()
    for timestamp in (1.0, 1.1):
        for can_id in REQUIRED:
            data = gripper if can_id == 0x2A8 else struct.pack(">ii", 90000, -90000)
            result.add(frame(can_id, data), timestamp)
    return result


class FeedbackTests(unittest.TestCase):
    def test_units_and_no_motion_authority(self):
        state = complete(struct.pack(">ihBB", 35000, -100, 0, 0)).snapshot(1.2, "v3")
        self.assertAlmostEqual(state["joint_rad"][0], math.pi / 2)
        self.assertAlmostEqual(state["joint_rad"][1], -math.pi / 2)
        self.assertAlmostEqual(state["gripper_width_m"], 0.035)
        self.assertFalse(state["identity_verified"])
        self.assertFalse(state["motion_authorized"])

    def test_v3_angle(self):
        state = complete(struct.pack(">ihBB", 90000, 0, 0, 1)).snapshot(1.2, "v3")
        self.assertIsNone(state["gripper_width_m"])
        self.assertAlmostEqual(state["gripper_angle_rad"], math.pi / 2)

    def test_invalid_or_stale(self):
        for protocol, now in (("unknown", 1.2), ("v2", 1.5), ("v3", 1.0)):
            with self.assertRaises(ValueError):
                complete().snapshot(now, protocol)
        with self.assertRaises(ValueError):
            complete(struct.pack(">ihBB", 0, 0, 0, 2)).snapshot(1.2, "v3")

    def test_missing_and_single_frame(self):
        feedback = Feedback()
        for can_id in REQUIRED:
            feedback.add(frame(can_id), 1.0)
        with self.assertRaises(ValueError):
            feedback.snapshot(1.1, "v2")

    def test_malformed_and_flags(self):
        for data in (
            b"x",
            frame(0x2A5, length=4),
            frame(0x800002A5),
            frame(0x400002A5),
            frame(0x200002A5),
        ):
            with self.assertRaises(ValueError):
                Feedback().add(data, 1.0)

    def test_unrelated_traffic_ignored(self):
        feedback = Feedback()
        feedback.add(frame(0x155), 1.0)
        self.assertFalse(feedback.samples)


class LinkTests(unittest.TestCase):
    def test_physical_and_bitrate_required(self):
        with tempfile.TemporaryDirectory() as root:
            device = Path(root) / "can0" / "device"
            device.mkdir(parents=True)
            info = {
                "ifname": "can0",
                "flags": ["UP"],
                "linkinfo": {
                    "info_kind": "can",
                    "info_data": {
                        "state": "ERROR-ACTIVE",
                        "bittiming": {"bitrate": 1000000},
                    },
                },
            }
            validate_link("can0", info, Path(root))
            info["linkinfo"]["info_kind"] = "vcan"
            with self.assertRaises(ValueError):
                validate_link("can0", info, Path(root))
            info["linkinfo"]["info_kind"] = "can"
            info["linkinfo"]["info_data"]["bittiming"]["bitrate"] = 500000
            with self.assertRaises(ValueError):
                validate_link("can0", info, Path(root))


if __name__ == "__main__":
    unittest.main()
