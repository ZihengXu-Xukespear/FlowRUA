"""Regression checks for the video overlay and operator subtitles."""

import os
from pathlib import Path

import pytest
from movie import RESULT, Film, caption_lines, ft, movement, robot_status

pytestmark = pytest.mark.skipif(
    not (Path(os.environ.get("FLOWRUA_RUNS_DIR", Path(__file__).resolve().parents[1] / "out" / "live")) / "01" / "cache" / "map.json").is_file(),
    reason="requires generated replay caches",
)


@pytest.mark.parametrize("key", list(RESULT))
def test_recorded_captions_fit(key):
    film = Film(key)
    for start, end, caption in film.cues:
        assert 0 <= start < end <= film.n / 25
        size, lines = caption_lines(caption)
        assert size >= 40
        assert 1 <= len(lines) <= 2
        assert all(ft(size, "s").getlength(line) <= 1480 for line in lines)
        assert " ".join(lines) == caption


@pytest.mark.parametrize("key", list(RESULT))
def test_status_is_independent_of_speech(key):
    film = Film(key)
    for i in range(0, len(film.d["phase"]), 2):
        phase = str(film.d["phase"][i])
        item = str(film.d["item"][i])
        dest = str(film.d["dest"][i])
        held = bool(film.d["paused"][i])
        title, line, _ = robot_status(phase, item, dest, held, key)
        assert title in ("ROBOT STATE", "INTERRUPTED", "COMPLETE")
        assert ft(26, "s").getlength(line) < 1080
        assert line
        assert movement(phase, item, dest, i)


def test_long_caption_wraps():
    size, lines = caption_lines("Hold it over the green pad for inspection " * 2)
    assert size >= 40 and len(lines) == 2
