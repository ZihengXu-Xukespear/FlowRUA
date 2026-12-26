"""Offline checks for the observation-only feedback recorder."""

import json

import pytest

import trace_observer as trace


def sample(stamp, **changes):
    return {
        "checked_at": stamp,
        "joint_deg": [0.0] * 6,
        "pose_mm_deg": [0.0] * 6,
        "gripper_mm": 10.0,
        "control_mode": 1,
        "teach_status": 2,
        "enabled_count": 6,
        "gripper_status": 64,
        **changes,
    }


class Clock:
    def __init__(self):
        self.t = 100.0

    def time(self):
        return self.t

    def monotonic(self):
        return self.t

    def sleep(self, delay):
        self.t += delay


def test_distinct_samples_preserve_timestamps_and_state_changes():
    clock = Clock()

    def read(now):
        stamp = int(now * 10) / 10
        return sample(stamp, enabled_count=6 if stamp < 100.3 else 5)

    result = trace.collect(0.65, read=read, clock=clock)
    stamps = [s["checked_at"] for s in result["samples"]]
    assert len(stamps) >= 5 and stamps == sorted(set(stamps))
    assert result["observation_only"] and result["complete"]
    assert result["state_changes"] == 1


@pytest.mark.parametrize(
    "second,reason",
    [
        (sample(100.7), "间隔"),
        (sample(100.1, joint_deg=[100.0] * 6), "跳变"),
        (sample(99.9), "倒退"),
    ],
)
def test_discontinuities_are_reported(second, reason):
    clock = Clock()
    reads = iter([sample(100.0), second])
    result = trace.collect(1, read=lambda _: next(reads), clock=clock)
    assert not result["complete"] and reason in result["error"]
    assert result["observation_only"]


def test_missing_feedback_is_reported():
    def missing(_):
        raise ValueError("无反馈")

    result = trace.collect(1, read=missing, clock=Clock())
    assert not result["complete"] and not result["samples"]
    assert "无反馈" in result["error"]


def test_stalled_feedback_is_reported():
    result = trace.collect(1, read=lambda _: sample(100), clock=Clock())
    assert not result["complete"] and "间隔" in result["error"]


def test_euler_wrap_is_not_a_jump():
    before = sample(100, pose_mm_deg=[0, 0, 0, 0, 0, 179])
    after = sample(100.1, pose_mm_deg=[0, 0, 0, 0, 0, -179])
    assert trace.discontinuity(before, after) is None


def test_save_is_exclusive_and_observation_only(tmp_path):
    dest = tmp_path / "trace.json"
    result = trace.collect(
        0.3, read=lambda now: sample(int(now * 10) / 10), clock=Clock()
    )
    trace.save(dest, result)
    data = json.loads(dest.read_text(encoding="utf8"))
    assert data["observation_only"] and "program" not in data
    with pytest.raises(FileExistsError):
        trace.save(dest, result)


@pytest.mark.parametrize("duration", [0, -1, float("nan"), float("inf"), 601])
def test_invalid_duration(duration):
    with pytest.raises(ValueError):
        trace.collect(duration, read=lambda _: sample(100), clock=Clock())
