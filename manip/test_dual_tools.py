"""Check the model input path, camera reference frames and physical outcomes."""

import mujoco as mj
import numpy as np
import pytest

from bench import PADS, Bench
from dual_matrix import evaluate
from dual_view import DualView
from policy import Plan, legal_labels
from record import context


def test_camera_mounts_follow_only_their_parent():
    b = Bench("03", dual=True)
    v = DualView(b.model)
    try:
        m, d = b.model, b.data
        global_camera = m.cam("global")
        wrist = m.cam("wrist")
        assert global_camera.bodyid[0] == 0
        assert wrist.bodyid[0] == m.body("link6").id
        old_pose = d.cam("wrist").xpos.copy()
        old_rotation = d.cam("wrist").xmat.copy()
        for angle in (0.0, 0.50):
            d.qpos[0] = angle
            mj.mj_forward(m, d)
            np.testing.assert_allclose(
                d.cam("global").xpos, [0, -0.30, 0.50], atol=1e-8
            )
            assert -d.cam("global").xmat.reshape(3, 3)[0, 2] > 0
            r = d.body("link6").xmat.reshape(3, 3)
            np.testing.assert_allclose(
                d.cam("wrist").xpos, d.body("link6").xpos + r @ wrist.pos, atol=1e-8
            )
            local = np.empty(9)
            mj.mju_quat2Mat(local, wrist.quat)
            np.testing.assert_allclose(
                d.cam("wrist").xmat.reshape(3, 3), r @ local.reshape(3, 3), atol=1e-7
            )
            q_before = d.qpos.copy()
            start = d.time
            pair = v.capture(d)
            pair.validate(require_shared_clock=True)
            assert (
                pair.skew_s == 0 and pair.global_frame.serial != pair.wrist_frame.serial
            )
            assert (
                pair.global_frame.rgb.shape
                == pair.wrist_frame.rgb.shape
                == (480, 640, 3)
            )
            assert np.mean(pair.global_frame.depth_m > 0) > 0.5
            assert not np.array_equal(pair.global_frame.rgb, pair.wrist_frame.rgb)
            assert d.time == start and np.array_equal(d.qpos, q_before)
        assert np.linalg.norm(old_pose - d.cam("wrist").xpos) > 0.01
        assert np.linalg.norm(old_rotation - d.cam("wrist").xmat) > 0.1
    finally:
        v.close()


def test_planner_has_only_unoccupied_destinations():
    b = Bench("03", dual=True)
    p = Plan(b)
    assert "GREEN" not in legal_labels(b)
    assert "GREEN" not in context(b, p).split("among ")[1].split(".")[0].split(", ")
    white_q = b.data.joint("white_free").qpos
    white_q[:2] = PADS["YELLOW"]
    mj.mj_forward(b.model, b.data)
    assert "GREEN" in legal_labels(b)
    assert "YELLOW" not in legal_labels(b)
    assert "INSPECT YELLOW" not in legal_labels(b)


@pytest.mark.parametrize(
    ("key", "action"), [("03", "GREEN"), ("04", "BLUE"), ("04", "INSPECT BLUE")]
)
def test_occupied_pad_rejected_before_first_tick(key, action):
    row = evaluate(key, action)
    assert not row["accepted"] and row["ticks"] == 0 and row["phase"] == "idle"


@pytest.mark.parametrize("key", ["03", "04"])
def test_inner_and_outer_stack_contact(key):
    row = evaluate(key, "STACK")
    assert row["passed"] and not row["finger_table_contact"]
