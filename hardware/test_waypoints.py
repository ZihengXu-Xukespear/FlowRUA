"""Offline recording checks, without starting cameras, CAN or the remote model."""

import json
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import waypoints as w


def sample(**changes):
    return {
        "checked_at": 1.0,
        "joint_deg": [0.1] * 6,
        "pose_mm_deg": [1.0] * 6,
        "gripper_mm": 0.8,
        "control_mode": 1,
        "teach_status": 0,
        "enabled_count": 6,
        "gripper_status": 192,
        "live": True,
        "complete": True,
        "can_error_frames": 0,
        "arm_status": 0,
        "fault_bits": 0,
        "gripper_mode": 0,
        **changes,
    }


@pytest.mark.parametrize(
    "change",
    [
        {"complete": False},
        {"live": False},
        {"checked_at": 0.1},
        {"checked_at": 2},
        {"joint_deg": [0] * 5},
        {"pose_mm_deg": None},
        {"gripper_mode": 1},
        {"gripper_status": 65},
        {"arm_status": 1},
        {"can_error_frames": 1},
        {"gripper_mm": float("nan")},
        {"fault_bits": 1},
        {"enabled_count": None},
    ],
)
def test_invalid_sample(change):
    with (
        patch.object(
            w.feedback_link, "latest", return_value=json.dumps(sample(**change))
        ),
        pytest.raises(ValueError),
    ):
        w.read_sample(1.1)


def test_no_cache_and_no_motor_commands(tmp_path):
    with (
        patch.object(w.feedback_link, "latest", return_value=None),
        pytest.raises(ValueError, match="CAN"),
    ):
        w.record("above", [], tmp_path)
    with pytest.raises(ValueError, match="未知"):
        w.record("move", [], tmp_path)
    assert not list(tmp_path.iterdir())


def test_collect_distinct_samples():
    stamps = iter([1, 1.25, 1.25, 1.5, 1.75, 2])
    with (
        patch.object(w.time, "time", return_value=1.0),
        patch.object(w.time, "sleep"),
        patch.object(
            w, "read_sample", side_effect=lambda _: sample(checked_at=next(stamps))
        ),
    ):
        assert [s["checked_at"] for s in w.collect()] == [1.25, 1.5, 1.75, 2]


@pytest.mark.parametrize(
    "change",
    [
        {"control_mode": 2},
        {"gripper_mm": 4},
        {"joint_deg": [0.4] * 6},
        {"pose_mm_deg": [3] * 6},
        {"teach_status": 1},
        {"enabled_count": 0},
    ],
)
def test_inconsistent_pose(change):
    with pytest.raises(ValueError, match="未记录"):
        w.summarize([sample(), sample(**change)])


def test_save_current_observation_only(tmp_path):
    with patch.object(w.feedback_link, "latest", return_value=json.dumps(sample())):
        observation = w.read_sample(1.2)
    readings = [dict(observation, checked_at=1 + i * 0.25) for i in range(4)]
    pair = SimpleNamespace(
        global_frame=SimpleNamespace(serial="123", monotonic=time.monotonic()),
        wrist_frame=SimpleNamespace(serial="456"),
    )
    with (
        patch.object(w, "collect", return_value=readings),
        patch("monitor_voice.current_pair", return_value=pair),
        patch("tray_targets.locate", return_value={"PICK_BLUE": {"pixel": [248, 350]}}),
    ):
        saved = w.record("reference", [], tmp_path)
    data = json.loads((tmp_path / saved["filename"]).read_text(encoding="utf-8"))
    assert data["samples"] == readings and data["observation_only"]
    assert data["blue_global_camera"] == {"pixel": [248, 350]}
    assert saved["samples"] == 4 and not saved["motion_sent"]
