"""Offline tests. No SSH, SCP or network connections are made."""

import subprocess
from pathlib import Path

import pytest

import recording_upload as uploader


@pytest.fixture(autouse=True)
def configured_host(monkeypatch):
    monkeypatch.setenv("FLOWRUA_SSH_HOST", "example-ssh-host")
    monkeypatch.setenv("FLOWRUA_SSH_KEY", str(Path.home() / ".ssh" / "id_rsa"))


@pytest.fixture
def recording(tmp_path):
    folder = tmp_path / "20261225_201323_a051bf"
    folder.mkdir()
    for name in ("cam1.mp4", "cam3.mp4", "manifest.json", "frames.csv"):
        (folder / name).write_bytes(name.encode())
    return folder


def result(code=0, error=""):
    return subprocess.CompletedProcess([], code, "", error)


def test_upload_verifies_and_publishes(recording, monkeypatch):
    calls, progress = [], []

    def run(args, **kwargs):
        calls.append(args)
        return result()

    monkeypatch.setattr(uploader, "command", run)
    location = uploader.upload(
        recording, progress=lambda done, total: progress.append((done, total))
    )
    assert location == "example-ssh-host:~/FlowRUA/recordings/20261225_201323_a051bf"
    assert [c[0] for c in calls] == ["ssh", *(["scp"] * 4), "ssh"]
    for call in calls:
        assert "StrictHostKeyChecking=yes" in call
        assert "BatchMode=yes" in call
        assert str(Path.home() / ".ssh" / "id_rsa") in call
    assert "sha256sum -c -" in calls[0][-1]
    assert "sha256sum -c -" in calls[-1][-1]
    assert "mv -T -n" in calls[-1][-1]
    for path in recording.iterdir():
        assert uploader.digest(path) in calls[-1][-1]
    assert progress[0][0] == 0 and progress[-1][0] == progress[-1][1]


def test_already_published_is_idempotent(recording, monkeypatch):
    calls = []
    monkeypatch.setattr(
        uploader, "command", lambda *a, **kw: calls.append(a) or result(10)
    )
    assert uploader.upload(recording).endswith(recording.name)
    assert len(calls) == 1


def test_remote_conflict_does_not_retry(recording, monkeypatch):
    monkeypatch.setattr(uploader, "command", lambda *a, **kw: result(17))
    with pytest.raises(ValueError, match="同名"):
        uploader.upload(recording)


def test_retry_keeps_staging_identity(recording, monkeypatch):
    calls = []
    failed = False

    def run(args, **kwargs):
        nonlocal failed
        calls.append(args)
        if args[0] == "scp" and not failed:
            failed = True
            return result(1, "temporary failure")
        return result()

    monkeypatch.setattr(uploader, "command", run)
    monkeypatch.setattr(uploader.time, "sleep", lambda _: None)
    uploader.upload(recording)
    first, second = [c for c in calls if c[0] == "ssh"][:2]
    assert first[-1] == second[-1]


@pytest.mark.parametrize("host", ["-oProxyCommand=bad", "a;id", "user@host", "a b"])
def test_rejects_host_injection(recording, host, monkeypatch):
    monkeypatch.setattr(
        uploader, "command", lambda *a, **kw: pytest.fail("no command expected")
    )
    with pytest.raises(ValueError, match="主机"):
        uploader.upload(recording, host)


@pytest.mark.parametrize("name", ["secret.txt", "cam2.mp4"])
def test_rejects_unexpected_file(recording, monkeypatch, name):
    (recording / name).write_text("private", encoding="utf8")
    monkeypatch.setattr(
        uploader, "command", lambda *a, **kw: pytest.fail("no command expected")
    )
    with pytest.raises(ValueError, match="不支持"):
        uploader.upload(recording)


def test_rejects_changed_file_before_transfer(recording, monkeypatch):
    calls = []

    def run(args, **kwargs):
        calls.append(args)
        (recording / "cam1.mp4").write_bytes(b"changed")
        return result()

    monkeypatch.setattr(uploader, "command", run)
    with pytest.raises(ValueError, match="发生变化"):
        uploader.upload(recording)
    assert len(calls) == 1
