"""Offline lifecycle tests. All inference, sensing and execution are faked."""

import asyncio
import threading
import time
from types import SimpleNamespace

import pytest

import task_loop as loop
import task_real


@pytest.fixture
def fake_observation(monkeypatch):
    frame = SimpleNamespace(serial="123456789012", monotonic=1)
    pair = SimpleNamespace(global_frame=frame, skew_s=0.01)
    target = {"xyz_mm": [10, 20, 500]}

    async def infer(*args):
        return "PICK_BLUE", 0.25

    monkeypatch.setattr(loop, "capture", lambda _: (None, "fake", {}, 0.01))
    monkeypatch.setattr(loop, "current_pair", lambda _: pair)
    monkeypatch.setattr(loop, "locate", lambda _: {"PICK_BLUE": target})
    monkeypatch.setattr(loop, "propose", infer)
    return target


def wait_for(tasks, phases, timeout=3):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        state = tasks.status()
        if state["phase"] in phases:
            return state
        time.sleep(0.01)
    pytest.fail(f"Timed out waiting for {phases}: {tasks.status()}")


def test_success_requires_verify_and_real_dispatch(fake_observation):
    sent = []

    def real(label, target, sensors, publish, cancelled, dispatch):
        assert label == "PICK_BLUE" and target == fake_observation
        publish("approach", "接近")
        dispatch(lambda: sent.append("fake command"))
        publish("grasp", "夹取")
        publish("lift", "抬升")
        publish("verify", "验证")
        return {"success": True, "detail": "已验证", "metrics": {"lift_mm": 70}}

    tasks = loop.Tasks([], real=real)
    tasks.submit("抓蓝块", "real")
    result = wait_for(tasks, {"succeeded", "failed", "blocked"})
    assert result["phase"] == "succeeded"
    assert result["motion_sent"] and not result["active"]
    assert result["metrics"]["lift_mm"] == 70 and sent == ["fake command"]
    assert [e["phase"] for e in result["events"]] == [
        "recognizing",
        "locating",
        "planning",
        "approach",
        "grasp",
        "lift",
        "verify",
        "succeeded",
    ]


@pytest.mark.parametrize("verify,dispatch_command", [(False, True), (True, False)])
def test_real_cannot_report_unverified_success(
    fake_observation, verify, dispatch_command
):
    def real(label, target, sensors, publish, cancelled, dispatch):
        if dispatch_command:
            dispatch(lambda: None)
        if verify:
            publish("verify", "验证")
        return {"success": True, "detail": "错误的成功"}

    tasks = loop.Tasks([], real=real)
    tasks.submit("抓蓝块", "real")
    result = wait_for(tasks, {"failed", "succeeded"})
    assert result["phase"] == "failed"
    assert "验证" in result["detail"]


def test_no_calibration_never_dispatches(monkeypatch, fake_observation):
    monkeypatch.setattr(
        task_real,
        "read_sample",
        lambda _: {"control_mode": 1, "enabled_count": 6, "gripper_mm": 10},
    )
    sent = []

    def real(label, target, sensors, publish, cancelled, dispatch):
        return task_real.run(label, target, sensors, publish, cancelled, dispatch)

    tasks = loop.Tasks([SimpleNamespace(serial="123456789012")], real=real)
    tasks.submit("抓蓝块", "real")
    state = wait_for(tasks, {"blocked", "failed"})
    assert state["phase"] == "blocked"
    assert "标定" in state["detail"] and "轨迹" in state["detail"]
    assert not state["motion_sent"] and not sent


def test_cancel_discards_late_inference(monkeypatch, fake_observation):
    started, cancelled = threading.Event(), threading.Event()

    async def slow(*args):
        started.set()
        try:
            await asyncio.sleep(20)
        finally:
            cancelled.set()

    monkeypatch.setattr(loop, "propose", slow)
    sent = []
    tasks = loop.Tasks([], real=lambda *args: sent.append(args))
    tasks.submit("抓蓝块", "real")
    assert started.wait(2)
    state = tasks.interrupt()
    assert state["phase"] == "cancelled" and not state["active"]
    assert cancelled.wait(2)
    assert tasks.status()["phase"] == "cancelled" and not sent


def test_cancel_orders_dispatch_and_rejects_late_commands(fake_observation):
    started, release, finished = threading.Event(), threading.Event(), threading.Event()
    sent = []

    def real(label, target, sensors, publish, cancelled, dispatch):
        dispatch(lambda: sent.append("first"))
        started.set()
        release.wait(2)
        try:
            dispatch(lambda: sent.append("late"))
        except loop.Blocked:
            pass
        finally:
            finished.set()
        return {"success": False, "detail": "cancelled"}

    tasks = loop.Tasks([], real=real)
    tasks.submit("抓蓝块", "real")
    assert started.wait(2)
    state = tasks.interrupt("paused")
    assert state["motion_sent"] and "未确认" in state["detail"]
    release.set()
    assert finished.wait(2)
    assert sent == ["first"]
    assert tasks.status()["phase"] == "paused"


def test_repeat_and_old_voice_generation_are_ignored(monkeypatch, fake_observation):
    started, release = threading.Event(), threading.Event()

    async def slow(*args):
        started.set()
        while not release.is_set():
            await asyncio.sleep(0.01)
        return "PICK_BLUE", 0.1

    monkeypatch.setattr(loop, "propose", slow)
    tasks = loop.Tasks([], real=lambda *args: {"success": False, "detail": "fake"})
    first = tasks.submit("抓蓝块", "real")
    assert started.wait(2)
    repeated = tasks.submit("抓蓝块", "real")
    assert repeated["id"] == first["id"]
    old_generation = tasks.onset()
    tasks.interrupt()
    stale = tasks.submit("抓黄块", "real", source="voice", expected=old_generation)
    assert stale["phase"] == "cancelled" and stale["id"] == first["id"]
    release.set()


def test_invalid_or_closed_requests_are_rejected():
    tasks = loop.Tasks([])
    for text, mode in (("", "real"), ("x" * 161, "real"), ("抓蓝块", "unknown")):
        with pytest.raises(ValueError):
            tasks.submit(text, mode)
    tasks.close()
    with pytest.raises(ValueError):
        tasks.submit("抓蓝块", "real")


def test_pause_and_cancel_do_not_need_inference(monkeypatch):
    def forbidden(*args):
        pytest.fail("control requests must not start inference")

    monkeypatch.setattr(loop, "propose", forbidden)
    tasks = loop.Tasks([])
    assert tasks.submit("暂停任务", "real")["phase"] == "paused"
    assert tasks.submit("取消任务", "real")["phase"] == "cancelled"
