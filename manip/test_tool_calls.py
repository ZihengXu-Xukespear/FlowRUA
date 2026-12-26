"""Local action contract and physical pause/restart tests."""

import asyncio
import copy
from types import SimpleNamespace

import numpy as np
import pytest

from bench import PADS, Bench
from planner import choose
from policy import Plan, safe_plan


def scene(key):
    return SimpleNamespace(
        key=key, objects=["red", "white"] if key in ("03", "04") else ["red"], ticks=0
    )


def state(plan):
    return copy.deepcopy(
        {
            k: v.tolist() if isinstance(v, np.ndarray) else v
            for k, v in vars(plan).items()
            if k != "b"
        }
    )


BASE = {"BLUE", "YELLOW"}
INSPECT = {"GREEN", "INSPECT BLUE", "INSPECT YELLOW"}
ALLOWED = {
    "01": BASE | INSPECT,
    "02": BASE | INSPECT,
    "03": (BASE | INSPECT | {"STACK"}) - {"GREEN"},
    "04": (BASE | INSPECT | {"STACK", "SWAP"}) - {"BLUE", "INSPECT BLUE"},
    "05": BASE | {"BLUE PRESS", "YELLOW PRESS"},
}
CANDIDATES = {
    "BLUE",
    "YELLOW",
    "GREEN",
    "STACK",
    "SWAP",
    "PRESS",
    "INSPECT BLUE",
    "INSPECT YELLOW",
    "INSPECT GREEN",
    "INSPECT STACK",
    "BLUE PRESS",
    "YELLOW PRESS",
    "GREEN PRESS",
    "STACK PRESS",
    "BLUE YELLOW",
    "SWAP BLUE",
    "BLUE SWAP",
    "PRESS BLUE",
    "INSPECT",
    "BLUE BLUE",
    "INSPECT BLUE PRESS",
    "BLUE PRESS YELLOW",
    "",
    "   ",
    "BLUE,",
    "BLUE\nYELLOW",
    "BLUE; PRESS",
    "blue()",
    '{"action":"BLUE"}',
    "__import__('os')",
    "蓝色",
    "BLUE\x00",
}


@pytest.mark.parametrize("key", sorted(ALLOWED))
@pytest.mark.parametrize("raw", sorted(CANDIDATES))
def test_scene_action_contract(key, raw):
    if raw in ALLOWED[key]:
        assert safe_plan(raw, scene(key))
    else:
        with pytest.raises(ValueError):
            safe_plan(raw, scene(key))


@pytest.mark.parametrize("raw", [None, 1, [], {}, b"BLUE"])
def test_nontext_rejected(raw):
    with pytest.raises(ValueError):
        safe_plan(raw, scene("01"))


def test_normalization_and_expansion():
    assert safe_plan("  blue \t", scene("01")) == [("red", "BLUE")]
    assert safe_plan("inspect yellow", scene("02")) == [("red", "YELLOW")]
    assert safe_plan("swap", scene("04")) == [
        ("red", "GREEN"),
        ("white", "YELLOW"),
        ("red", "BLUE"),
    ]
    assert safe_plan("yellow press", scene("05")) == [
        ("red", "YELLOW"),
        ("button", "PRESS"),
    ]


@pytest.mark.parametrize(
    "phase",
    [
        "approach",
        "descend",
        "lower",
        "touch",
        "release",
        "retreat",
        "inspect",
        "scanning",
        "aim",
        "press",
        "retract",
        "done",
    ],
)
def test_rejection_does_not_change_plan(phase):
    plan = Plan(scene("05"))
    plan.accept("BLUE")
    plan.phase = phase
    before = state(plan)
    with pytest.raises(ValueError):
        plan.accept("YELLOW PRESS")
    assert state(plan) == before


def test_wrong_item_and_swap_rejected_without_losing_queue():
    plan = Plan(scene("04"))
    plan.accept("SWAP")
    plan.phase = "transfer"
    plan.item = "white"
    plan.dest = "YELLOW"
    plan.todo = [("red", "BLUE")]
    before = state(plan)
    with pytest.raises(ValueError):
        plan.accept("BLUE")
    assert state(plan) == before


@pytest.mark.parametrize("phase", ["close", "lift", "transfer"])
def test_permitted_retarget_replaces_pending_plan(phase):
    plan = Plan(scene("05"))
    plan.accept("BLUE PRESS")
    plan.phase = phase
    plan.accept("YELLOW")
    assert plan.dest == "YELLOW"
    assert plan.todo == []
    assert not plan.scan
    assert plan.last_retarget == "BLUE"


class StubSession:
    def __init__(self):
        self.calls = []

    async def ask(self, text, status, image):
        self.calls.append((text, status, image))
        return {"raw": "BLUE"}


@pytest.mark.parametrize(
    "event",
    [
        {"type": "onset", "text": ""},
        {"type": "partial", "text": "blue"},
        {"type": "final", "text": "  "},
    ],
)
def test_only_final_nonempty_transcript_calls_model(event):
    session = StubSession()
    with pytest.raises(ValueError):
        asyncio.run(choose(session, event, "state", "image"))
    assert session.calls == []


def test_final_calls_model_once_with_current_inputs():
    session = StubSession()
    result = asyncio.run(
        choose(session, {"type": "final", "text": "Use blue."}, "state", "image")
    )
    assert result == {"raw": "BLUE"}
    assert session.calls == [("Use blue.", "state", "image")]


def advance_to(plan, predicate, limit=2500):
    for _ in range(limit):
        if predicate():
            return
        if plan.done:
            break
        plan.step()
    pytest.fail(f"phase not reached: {plan.phase}, item={plan.item}, dest={plan.dest}")


def test_physical_hold_and_retarget():
    bench = Bench("03")
    plan = Plan(bench)
    plan.accept("BLUE")
    advance_to(plan, lambda: plan.phase == "transfer")
    age, ticks = plan.age, bench.ticks
    control = bench.data.ctrl.copy()
    for _ in range(15):
        plan.step(paused=True)
    assert plan.phase == "transfer" and plan.age == age
    assert bench.ticks == ticks + 15
    np.testing.assert_allclose(bench.data.ctrl, control)
    assert min(bench.forces["red"]) > 0.01
    plan.accept("STACK")
    advance_to(plan, lambda: plan.done)
    assert bench.stack
    delta = bench.xyz("red") - bench.xyz("white")
    assert np.linalg.norm(delta[:2]) < 0.015
    assert 0.035 < delta[2] < 0.045


def test_swap_reissue_during_last_red_transfer():
    bench = Bench("04")
    plan = Plan(bench)
    plan.accept("SWAP")
    advance_to(
        plan, lambda: plan.phase == "transfer" and plan.item == "red" and not plan.todo
    )
    assert np.linalg.norm(bench.xyz("white")[:2] - np.array(PADS["YELLOW"])) < 0.015
    before = state(plan)
    with pytest.raises(ValueError):
        plan.accept("SWAP")
    assert state(plan) == before
    advance_to(plan, lambda: plan.done)
    assert np.linalg.norm(bench.xyz("red")[:2] - np.array(PADS["BLUE"])) < 0.015
