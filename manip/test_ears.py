"""Focused tests for streaming block handling. The CPU model is tested separately."""

import queue

import numpy as np
import pytest

from ears import BLOCK, Ears, pcm16k


def fake_ears():
    e = Ears.__new__(Ears)
    e.threshold = 0.009
    e.endpoint_blocks = 24
    e.partial_blocks = 40
    e.events = queue.SimpleQueue()
    e.closed = False
    e.failure = None
    e.pre, e.blocks = [], []
    e.talking = False
    e.quiet = e.since_partial = e.index = e.tick = e.begin = 0
    e.jobs = []
    e._schedule = lambda final: e.jobs.append((e.index, final, pcm16k(e.blocks)))
    return e


def test_pcm_conversion():
    a = np.full((BLOCK, 2), 16384, dtype=np.int16)
    b = np.full((BLOCK, 2), -16384, dtype=np.int16)
    output = pcm16k([a, b])
    assert output.dtype == np.float32
    assert output.shape == (640,)
    assert np.all(output[:320] == 0.5)
    assert np.all(output[320:] == -0.5)


def test_two_utterances_and_single_endpoint_each():
    e = fake_ears()
    quiet = np.zeros((BLOCK, 2), dtype=np.int16)
    voice = np.full((BLOCK, 2), 5000, dtype=np.int16)
    events = []
    for block in (
        [quiet] * 10 + [voice] * 95 + [quiet] * 30 + [voice] * 45 + [quiet] * 30
    ):
        events.extend(e.feed(block))
    assert [(x["type"], x["id"]) for x in events] == [("onset", 1), ("onset", 2)]
    assert [(index, final) for index, final, _ in e.jobs] == [
        (1, False),
        (1, False),
        (1, True),
        (2, False),
        (2, True),
    ]
    assert e.jobs[0][2].size < e.jobs[2][2].size
    assert not e.talking


def test_short_pause_does_not_end_utterance():
    e = fake_ears()
    quiet = np.zeros((BLOCK, 2), dtype=np.int16)
    voice = np.full((BLOCK, 2), 5000, dtype=np.int16)
    for b in [voice] * 10 + [quiet] * 12 + [voice] * 10 + [quiet] * 24:
        e.feed(b)
    assert len(e.jobs) == 1
    assert e.jobs[0][0:2] == (1, True)


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((960, 2), dtype=np.float32),
        np.zeros((480, 2), dtype=np.int16),
        np.zeros((960,), dtype=np.int16),
    ],
)
def test_invalid_blocks(bad):
    with pytest.raises(ValueError):
        fake_ears().feed(bad)


def test_async_events_are_drained_once():
    e = fake_ears()
    e.events.put({"type": "final", "text": "Hello.", "id": 1})
    silence = np.zeros((BLOCK, 2), dtype=np.int16)
    assert e.feed(silence)[0]["text"] == "Hello."
    assert e.feed(silence) == []
