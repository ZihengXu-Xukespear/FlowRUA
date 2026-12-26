"""Offline tests. No network, cameras, or robot are accessed."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

import recording_sources as src

JPEG = b"\xff\xd8test\xff\xd9"


@pytest.mark.parametrize(
    ("data", "meta"),
    [
        (JPEG, {"seq": 2, "time": 9900}),
        (b"bad", {"seq": 2, "time": 9900}),
        (JPEG, {"seq": 2, "time": 7000}),
        (JPEG, {"seq": 2, "time": 11000}),
        (JPEG, {"seq": True, "time": 9900}),
        (JPEG, {"seq": -1, "time": 9900}),
        (JPEG, None),
    ],
)
def test_frame_validation(data, meta):
    if data == JPEG and meta == {"seq": 2, "time": 9900}:
        assert src.parse_frame(data, meta, 10) == (9.9, 2)
    else:
        with pytest.raises(ValueError):
            src.parse_frame(data, meta, 10)


def test_monitor_reuses_frames_and_deduplicates(monkeypatch):
    published, statuses = [], []
    source = src.Sources(lambda *a: published.append(a), lambda *a: statuses.append(a))
    calls = []

    def get(path):
        calls.append(path)
        if path == "/inventory":
            return 200, {}, json.dumps({"serials": list(src.SERIALS[:2])}).encode()
        if len(calls) >= 4:
            source.stop.set()
        meta = {"seq": 42, "time": src.time.monotonic() * 1000}
        return 200, {"X-Frame": json.dumps(meta)}, JPEG

    monkeypatch.setattr(source, "_get", get)
    source._monitor(0)
    assert len(published) == 1
    assert published[0][0] == 0 and published[0][1] == JPEG and published[0][3] == 42
    assert calls == [
        "/inventory",
        "/frame/0?after=-1",
        "/frame/0?after=42",
        "/frame/0?after=42",
    ]
    assert statuses == [(0, "在线")]


def test_wrong_serial_never_publishes(monkeypatch):
    published, statuses = [], []
    source = src.Sources(lambda *a: published.append(a), lambda *a: statuses.append(a))

    def get(path):
        assert path == "/inventory"
        source.stop.set()
        return 200, {}, b'{"serials":["wrong","wrong"]}'

    monkeypatch.setattr(source, "_get", get)
    source._monitor(1)
    assert not published and "序列号不匹配" in statuses[0][1]


def test_third_camera_stops_pipeline(monkeypatch):
    published, statuses = [], []
    source = src.Sources(lambda *a: published.append(a), lambda *a: statuses.append(a))
    events = []

    class Config:
        def enable_device(self, serial):
            events.append(("serial", serial))

        def enable_stream(self, *args):
            events.append(("stream", args))

    class Pipeline:
        def start(self, config):
            events.append(("start",))

        def wait_for_frames(self, timeout):
            frame = SimpleNamespace(
                get_data=lambda: np.zeros((480, 640, 3), dtype=np.uint8),
                get_frame_number=lambda: 8,
            )
            source.stop.set()
            return SimpleNamespace(get_color_frame=lambda: frame)

        def stop(self):
            events.append(("stop",))

    sdk = SimpleNamespace(
        pipeline=Pipeline,
        config=Config,
        stream=SimpleNamespace(color="color"),
        format=SimpleNamespace(rgb8="rgb8"),
    )
    monkeypatch.setattr(src, "load_sdk", lambda: sdk)
    source._realsense(2)
    assert events == [
        ("serial", src.SERIALS[2]),
        ("stream", ("color", 640, 480, "rgb8", 30)),
        ("start",),
        ("stop",),
    ]
    assert published[0][0] == 2 and published[0][1].startswith(b"\xff\xd8")
    assert published[0][3] == 8
    assert statuses == [(2, "在线")]
