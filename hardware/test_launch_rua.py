"""Pure mocks. These tests never open hardware, a browser or an SSH tunnel."""

import urllib.error
from contextlib import contextmanager
from unittest.mock import Mock

import pytest

import launch_rua as launch


def test_healthy_monitor_is_reused(monkeypatch):
    events = []

    @contextmanager
    def connection(**kwargs):
        events.append(kwargs)
        yield

    monkeypatch.setattr(launch, "connection", connection)
    monkeypatch.setattr(launch, "monitor_ready", lambda: True)
    spawn = Mock()
    monkeypatch.setattr(launch.subprocess, "Popen", spawn)
    browser = Mock(return_value=True)
    monkeypatch.setattr(launch.webbrowser, "open", browser)
    monkeypatch.setattr(launch.time, "sleep", Mock(side_effect=KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        launch.run()
    assert events == [{"remote": True, "auto": True}]
    spawn.assert_not_called()
    browser.assert_called_once_with(launch.PAGE)


def test_owned_monitor_is_cleaned_up(monkeypatch):
    child = Mock()
    child.poll.return_value = None
    monkeypatch.setattr(launch, "monitor_ready", lambda: False)

    @contextmanager
    def connection(**kwargs):
        yield

    monkeypatch.setattr(launch, "connection", connection)
    spawn = Mock(return_value=child)
    monkeypatch.setattr(launch.subprocess, "Popen", spawn)
    wait = Mock()
    monkeypatch.setattr(launch, "wait_for_monitor", wait)
    monkeypatch.setattr(launch.webbrowser, "open", Mock(return_value=True))
    monkeypatch.setattr(launch.time, "sleep", Mock(side_effect=KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        launch.run()
    assert spawn.call_args.args[0] == [
        launch.sys.executable,
        str(launch.HERE / "monitor.py"),
        "--no-open",
    ]
    wait.assert_called_once_with(child)
    child.terminate.assert_called_once()
    child.wait.assert_called_once_with(timeout=5)


def test_failed_start_cleans_only_own_process(monkeypatch):
    child = Mock()
    child.poll.return_value = None
    monkeypatch.setattr(launch, "monitor_ready", lambda: False)

    @contextmanager
    def connection(**kwargs):
        yield

    monkeypatch.setattr(launch, "connection", connection)
    monkeypatch.setattr(launch.subprocess, "Popen", Mock(return_value=child))
    monkeypatch.setattr(
        launch, "wait_for_monitor", Mock(side_effect=RuntimeError("failed"))
    )
    browser = Mock()
    monkeypatch.setattr(launch.webbrowser, "open", browser)
    with pytest.raises(RuntimeError, match="failed"):
        launch.run()
    child.terminate.assert_called_once()
    browser.assert_not_called()


def test_health_checks_identity_without_proxy(monkeypatch):
    response = Mock()
    response.__enter__ = Mock(return_value=response)
    response.__exit__ = Mock(return_value=False)
    response.read.return_value = launch.HEALTH
    opener = Mock()
    opener.open.return_value = response
    build = Mock(return_value=opener)
    monkeypatch.setattr(launch.urllib.request, "build_opener", build)
    assert launch.monitor_ready()
    assert isinstance(build.call_args.args[0], launch.urllib.request.ProxyHandler)
    opener.open.assert_called_once_with(launch.URL + "/health", timeout=1)
    opener.open.side_effect = urllib.error.URLError("offline")
    assert not launch.monitor_ready()


def test_wait_reports_exited_child(monkeypatch):
    monkeypatch.setattr(launch, "monitor_ready", lambda: False)
    child = Mock()
    child.poll.return_value = 2
    with pytest.raises(RuntimeError, match="提前退出"):
        launch.wait_for_monitor(child)
