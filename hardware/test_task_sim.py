"""Worker boundary tests. No camera, CAN, or remote service is accessed."""

import base64
import json
import subprocess
import sys

import task_sim


def test_reject_unknown_and_cancel_before_launch(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("worker should not be launched")

    monkeypatch.setattr(task_sim.subprocess, "Popen", forbidden)
    for label, cancelled in (("UNKNOWN", False), ("PICK_BLUE", True)):
        result = task_sim.run(
            label, forbidden, lambda cancelled=cancelled: cancelled, forbidden
        )
        assert result["success"] is False


def test_worker_events_and_result(monkeypatch):
    events = [
        {
            "type": "progress",
            "phase": "grasp",
            "detail": "夹取",
            "metrics": {"width_mm": 40},
        },
        {"type": "frame", "jpeg": base64.b64encode(b"test-jpeg").decode()},
        {
            "type": "result",
            "result": {"success": True, "detail": "完成", "metrics": {"lift_mm": 100}},
        },
    ]
    script = (
        "import sys;sys.stdout.write("
        + repr("\n".join(json.dumps(x) for x in events))
        + ");sys.stdout.flush()"
    )
    original = subprocess.Popen

    def start(*args, **kwargs):
        return original([sys.executable, "-u", "-c", script], **kwargs)

    monkeypatch.setattr(task_sim.subprocess, "Popen", start)
    progress, frames = [], []
    result = task_sim.run(
        "PICK_BLUE", lambda *v: progress.append(v), lambda: False, frames.append
    )
    assert result["success"] is True
    assert progress == [("grasp", "夹取", {"width_mm": 40})]
    assert frames == [b"test-jpeg"]


def test_cancel_terminates_owned_worker(monkeypatch):
    original = subprocess.Popen
    workers = []

    def start(*args, **kwargs):
        proc = original(
            [sys.executable, "-u", "-c", "import time;time.sleep(30)"], **kwargs
        )
        workers.append(proc)
        return proc

    monkeypatch.setattr(task_sim.subprocess, "Popen", start)
    result = task_sim.run(
        "PICK_YELLOW", lambda *v: None, lambda: bool(workers), lambda _: None
    )
    assert not result["success"] and "取消" in result["detail"]
    assert workers[0].poll() is not None
