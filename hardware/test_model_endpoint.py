"""Check the model endpoint without network access."""

from unittest.mock import Mock

import httpx
import pytest

import station


def test_advertised_model_and_auth(monkeypatch):
    request = Mock()
    response = Mock()
    response.json.return_value = {"data": [{"id": station.MODEL}]}
    request.return_value = response
    monkeypatch.setattr(station.httpx, "get", request)
    monkeypatch.setattr(station, "api_headers", lambda: {"Authorization": "Bearer test"})
    assert station.check_model() == station.MODEL
    request.assert_called_once_with(
        station.API_URL + "/models",
        headers={"Authorization": "Bearer test"},
        trust_env=False,
        timeout=2.0,
    )
    response.raise_for_status.assert_called_once()


def test_unadvertised_model_is_rejected(monkeypatch):
    response = Mock()
    response.json.return_value = {"data": [{"id": "different-model"}]}
    monkeypatch.setattr(station.httpx, "get", lambda *a, **kw: response)
    with pytest.raises(ValueError, match="not advertised"):
        station.check_model()


def test_connection_does_not_start_or_stop_ssh(monkeypatch):
    def unavailable():
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(station, "check_model", unavailable)
    with pytest.raises(RuntimeError, match="Model endpoint unavailable"):
        with station.connection(remote=True, auto=True):
            pytest.fail("Unavailable endpoint must not be accepted")
    with station.connection(remote=False):
        pass
