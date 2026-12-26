"""Offline checks only. No device connection and no real station profile."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import piper_station as mod
from task_loop import Blocked


def program():
    return {
        "surface_mm": [0, 0, 0],
        "start_deg": [0] * 6,
        "approach_deg": [[0.25] * 6],
        "lift_deg": [[0.5] * 6],
        "tolerance_mm": 4,
        "min_lift_mm": 30,
        "held_mm": 39,
        "closed_mm": 34,
        "open_mm": 55,
        "force_n": 0.5,
        "min_force_n": 0.1,
    }


def test_profile_rejects_wrong_endpoint():
    pytest.importorskip("pyAgxArm", reason="optional PiPER forward kinematics")
    with pytest.raises(Blocked):
        mod.check_geometry(program(), [0, 0, 125, 0, 0, 0])


def test_profile_rejects_sparse_and_invalid_points():
    bounds = [(-1, 1)] * 6
    p = program()
    mod.validate_program(p, bounds)
    with pytest.raises(Blocked):
        mod.validate_program(dict(p, approach_deg=[[1] * 6]), bounds)
    with pytest.raises(Blocked):
        mod.validate_program(dict(p, start_deg=[float("nan")] * 6), bounds)


def test_missing_profile_does_not_open_can(tmp_path):
    with pytest.raises(FileNotFoundError), mod.commissioned(tmp_path / "none", []):
        pytest.fail("no profile")


@pytest.mark.parametrize("cancel_after_first", [True, False])
def test_measured_feedback_loop(monkeypatch, cancel_after_first):
    clock = SimpleNamespace(t=100.0)
    monkeypatch.setattr(
        mod,
        "time",
        SimpleNamespace(
            time=lambda: clock.t,
            monotonic=lambda: clock.t,
            sleep=lambda dt: setattr(clock, "t", clock.t + dt),
        ),
    )
    arm, hand = Mock(), Mock()
    s = mod.Station(arm, hand, {}, {"PICK_BLUE": program()})
    s.last_ui = clock.t

    def feedback():
        pos = arm.move_j.call_count * 0.25
        held = hand.move_gripper_m.called
        return {
            "checked_at": clock.t,
            "at_goal": True,
            "joint_deg": [pos] * 6,
            "gripper_mm": 39 if held else 55,
            "force_n": 0.3 if held else 0,
        }

    monkeypatch.setattr(s, "read", feedback)

    def run():
        s.perform(
            "PICK_BLUE",
            Mock(),
            lambda: cancel_after_first and arm.move_j.called,
            lambda fn: fn(),
            Mock(),
        )

    if cancel_after_first:
        with pytest.raises(Blocked):
            run()
        assert arm.move_j.call_count == 1 and not hand.move_gripper_m.called
    else:
        run()
        assert arm.move_j.call_count == 2
        hand.move_gripper_m.assert_called_once()
    with pytest.raises(Blocked):
        run()
    arm.enable.assert_not_called()
    arm.set_motion_mode.assert_not_called()
