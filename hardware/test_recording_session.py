"""Offline recording tests using synthetic JPEGs and local FFmpeg only."""

import csv
import io
import json
import shutil
import subprocess
import threading
import time

import pytest
from PIL import Image

import recording_session as session

SERIALS = ("global-test", "wrist-test", "side-test")


def jpeg():
    buf = io.BytesIO()
    Image.new("RGB", (640, 480), (40, 100, 160)).save(buf, "JPEG")
    return buf.getvalue()


@pytest.mark.parametrize("missing", [0, 2])
def test_start_requires_each_recorded_camera(tmp_path, monkeypatch, missing):
    monkeypatch.setattr(session, "upload", lambda *a, **k: pytest.fail("no upload"))
    feeds = session.Feeds(SERIALS)
    frame = jpeg()
    for index in (0, 1, 2):
        if index != missing:
            feeds.publish(index, frame, time.monotonic(), 1)
    recorder = session.Recorder(tmp_path, feeds)
    with pytest.raises(ValueError):
        recorder.start()
    assert recorder.status()["phase"] == "idle"
    assert not recorder.history


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
    reason="Local FFmpeg and FFprobe required",
)
def test_start_stop_records_global_and_side_without_wrist(tmp_path, monkeypatch):
    monkeypatch.setenv("FLOWRUA_SSH_HOST", "example-ssh-host")
    monkeypatch.setattr(session, "RESERVE", 0)
    delivered = threading.Event()
    uploads = []

    def upload(folder, progress=None):
        uploads.append(folder)
        if progress:
            progress(1, 1)
        delivered.set()
        return "test-host:" + folder.name

    monkeypatch.setattr(session, "upload", upload)
    feeds = session.Feeds(SERIALS)
    frame = jpeg()
    stop = threading.Event()

    def feed():
        seq = 0
        while not stop.is_set():
            seq += 1
            stamp = time.monotonic()
            for index in (0, 2):
                feeds.publish(index, frame, stamp, seq)
            stop.wait(1 / 30)

    producer = threading.Thread(target=feed)
    producer.start()
    recorder = session.Recorder(tmp_path, feeds)
    try:
        deadline = time.monotonic() + 3
        while not feeds.status()[2]["live"] and time.monotonic() < deadline:
            time.sleep(0.01)
        assert [c["live"] for c in recorder.status()["cameras"]] == [True, False, True]
        key = recorder.start()
        assert recorder.status()["phase"] == "recording"
        with pytest.raises(ValueError):
            recorder.start()
        with pytest.raises(ValueError):
            recorder.stop("wrong-id")
        time.sleep(0.5)
        recorder.stop(key)
        recorder.close()
        assert delivered.wait(10), recorder.status()
        folder = tmp_path / key
        assert uploads == [folder]
        assert {p.name for p in folder.iterdir()} == {
            "cam1.mp4",
            "cam3.mp4",
            "frames.csv",
            "manifest.json",
        }
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
        assert [c["file"] for c in manifest["cameras"]] == ["cam1.mp4", "cam3.mp4"]
        assert "腕部" not in json.dumps(manifest, ensure_ascii=False)
        with (folder / "frames.csv").open(encoding="utf8", newline="") as stream:
            rows = csv.reader(stream)
            header = next(rows)
            assert not any("cam2" in field for field in header)
            count = sum(1 for _ in rows)
        assert count == manifest["frames"] > 0
        for name in ("cam1.mp4", "cam3.mp4"):
            result = subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=nb_frames",
                    "-of",
                    "json",
                    str(folder / name),
                ],
                timeout=20,
            )
            assert int(json.loads(result)["streams"][0]["nb_frames"]) == count
    finally:
        recorder.close()
        stop.set()
        producer.join(timeout=3)
