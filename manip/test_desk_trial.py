"""Offline regression tests for the saved tabletop. Never uses the CAN bus."""

import json
from pathlib import Path

import pytest
from desk_trial import fk_errors, trial

SCENE = json.loads(
    (
        Path(__file__).resolve().parents[1] / "examples" / "desk_scene.json"
    ).read_text(encoding="utf8")
)


def test_observed_flange_matches_sdk_geometry():
    original_zero, original_current, zero, current = fk_errors(SCENE)
    assert min(original_zero["error_mm"], original_current["error_mm"]) > 9
    assert max(zero["error_mm"], current["error_mm"]) < 0.1


@pytest.mark.parametrize("color", ["blue", "yellow"])
def test_nominal_contact_grasp(color):
    result = trial(SCENE, color=color)
    assert result["success"] and result["target"] == color
    assert result["stable_s"] >= 0.3
    assert result["final"]["lift_mm"] >= 50
    assert not result["final"]["supported"]
    assert min(result["final"]["finger_n"]) > 0.01
    assert not result["other_contacts"]
    assert result["other_block_displacement_mm"] < 2


@pytest.mark.parametrize(
    ("yaw", "height", "contact"),
    [(3, 0, "rim_"), (0, 10, "task_table")],
)
def test_pose_error_cannot_count_as_success(yaw, height, contact):
    result = trial(SCENE, yaw, height)
    assert not result["success"]
    assert result["reason"] == "unintended_contact"
    assert any(contact in name for name in result["other_contacts"])


def test_real_profile_is_not_a_simulation_snapshot():
    with pytest.raises(ValueError, match="simulator scene"):
        trial({"kind": "piper.commissioned.v1"})
