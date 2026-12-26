"""No live hardware, network or microphone is accessed by these tests."""

import asyncio
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

import proposals
import station
from panel import Panel
from rgbd_live import Frame, Intrinsics, red_targets


def frame():
    rgb = np.zeros((64, 64, 3), np.uint8)
    rgb[10:40, 16:42, 0] = 200
    return Frame(
        rgb,
        np.full((64, 64), 0.8),
        1.0,
        "SYNTHETIC",
        Intrinsics(64, 64, 100, 100, 32, 32),
        55,
        54,
    )


def test_live_frame():
    f = frame()
    assert proposals.validate_frame(f, 1.08) == 1
    with patch("station.time.monotonic", return_value=1.05):
        image, description = station.observation(f, red_targets(f))
    assert image.size == (64, 64)
    assert "0.800 m" in description and f.serial not in description
    f.depth_m[:] = 0
    with pytest.raises(ValueError):
        proposals.validate_frame(f, 1.1)


def test_stale_and_clock():
    f = frame()
    for now in (0.99, 1.51):
        with pytest.raises(ValueError):
            proposals.validate_frame(f, now)
    f.depth_timestamp_ms = 1000
    with pytest.raises(ValueError):
        proposals.validate_frame(f, 1.1)
    latest = station.Latest()
    latest.value = f
    with pytest.raises(RuntimeError):
        latest.get()
    latest.failure = OSError("lost")
    with pytest.raises(RuntimeError):
        latest.get()


def test_panel_stale():
    f = frame()
    p = Panel(False, "中文")
    p.accept({"kind": "frame", "frame": f, "targets": red_targets(f)})
    assert p.point(28, 28, 1.1) is not None
    p.render(1.7)
    assert p.selected is None and p.point(18, 18, 1.9) is None


@pytest.mark.parametrize(
    "line", ["", "ACCEPT BLUE", "move(0)", "BLUE; PRESS", "Click 55 110"]
)
def test_reject(line):
    with pytest.raises(ValueError):
        proposals.parse_label(line)


def test_modes():
    opts = station.options([])
    assert not opts.remote and not opts.connect
    assert opts.language == "zh"
    with pytest.raises(SystemExit):
        station.options(["--mic-only", "--remote"])
    with pytest.raises(SystemExit):
        station.options(["--connect"])


def test_superseded_result():
    async def run():
        turns = proposals.Turns()
        replies = []

        async def fake(text, *args):
            replies.append(text)
            if text == "old":
                try:
                    await asyncio.sleep(30)
                except asyncio.CancelledError:
                    return "BLUE", 0.5
            return "YELLOW", 0.3

        with patch.object(proposals, "propose", fake):
            turns.onset(1)
            ev = {"id": 1, "type": "partial", "text": "old"}
            assert not turns.submit(ev, None, "")
            ev["type"] = "final"
            assert turns.submit(ev, None, "")
            assert not turns.submit(ev, None, "")
            await asyncio.sleep(0)
            turns.onset(2)
            await asyncio.sleep(0)
            assert turns.poll() is None
            assert not turns.submit(ev, None, "")
            assert turns.submit(
                {"id": 2, "type": "final", "text": "replacement"}, None, ""
            )
            await asyncio.sleep(0)
            assert turns.poll() == ("YELLOW", 0.3)
            assert replies == ["old", "replacement"]

    asyncio.run(run())


def test_no_input_authority():
    p = proposals.Turns()
    assert not p.submit({"type": "final", "text": "BLUE", "id": 1}, None, "")
    assert not hasattr(p, "send_can")


def test_missing_adapter():
    import windows_feedback

    with pytest.raises(ValueError):
        windows_feedback.receive(0, "v2", 0.1, False, backend=SimpleNamespace())
