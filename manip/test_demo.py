"""Regression tests for the offline manipulation replay."""

import json

import pytest

import demo


def test_stack_replay():
    assert demo.run("03")


def test_rejects_noncausal_event_order(tmp_path, monkeypatch):
    folder = tmp_path / "runs" / "03"
    folder.mkdir(parents=True)
    events = {
        "interrupt": 10,
        "turns": [
            {"raw": "BLUE", "received": 11},
            {"raw": "STACK", "received": 20},
        ],
    }
    (folder / "events.json").write_text(json.dumps(events), encoding="utf-8")
    monkeypatch.setattr(demo, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="invalid event ordering"):
        demo.run("03")
