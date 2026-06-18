from __future__ import annotations

import types

import pytest

from src import model_utils


class _FakeLoggedModel:
    def __init__(self, source_run_id: str | None, name: str | None) -> None:
        self.source_run_id = source_run_id
        self.name = name


class _FakeClient:
    """MlflowClient minimal : renvoie le logged model fourni au constructeur."""

    def __init__(self, logged_model: _FakeLoggedModel | None = None, raise_exc: Exception | None = None) -> None:
        self._logged_model = logged_model
        self._raise_exc = raise_exc

    def get_logged_model(self, model_id: str) -> _FakeLoggedModel:
        if self._raise_exc is not None:
            raise self._raise_exc
        return self._logged_model


# ── get_source_run_id ───────────────────────────────────────────────────


def test_get_source_run_id_parses_runs_uri() -> None:
    assert model_utils.get_source_run_id("runs:/abc123/model") == "abc123"


def test_get_source_run_id_resolves_logged_model(monkeypatch) -> None:
    fake = _FakeClient(_FakeLoggedModel(source_run_id="run-xyz", name="xgboost_tuned"))
    monkeypatch.setattr(model_utils, "MlflowClient", lambda: fake)
    assert model_utils.get_source_run_id("models:/m-abc123") == "run-xyz"


def test_get_source_run_id_rejects_unknown_format() -> None:
    with pytest.raises(ValueError):
        model_utils.get_source_run_id("file:///tmp/model")


def test_get_source_run_id_wraps_client_error(monkeypatch) -> None:
    fake = _FakeClient(raise_exc=RuntimeError("boom"))
    monkeypatch.setattr(model_utils, "MlflowClient", lambda: fake)
    with pytest.raises(ValueError):
        model_utils.get_source_run_id("models:/m-abc123")


# ── resolve_model_uri_for_registry ──────────────────────────────────────


def test_resolve_model_uri_for_registry_passthrough_for_runs_uri() -> None:
    uri = "runs:/abc123/model"
    assert model_utils.resolve_model_uri_for_registry(uri) == uri


def test_resolve_model_uri_for_registry_converts_logged_model(monkeypatch) -> None:
    fake = _FakeClient(_FakeLoggedModel(source_run_id="run-xyz", name="xgboost_tuned"))
    monkeypatch.setattr(model_utils, "MlflowClient", lambda: fake)
    resolved = model_utils.resolve_model_uri_for_registry("models:/m-abc123")
    assert resolved == "runs:/run-xyz/xgboost_tuned"


def test_resolve_model_uri_for_registry_falls_back_on_error(monkeypatch) -> None:
    fake = _FakeClient(raise_exc=RuntimeError("boom"))
    monkeypatch.setattr(model_utils, "MlflowClient", lambda: fake)
    original = "models:/m-abc123"
    # En cas d'échec de résolution, l'URI d'origine est renvoyée inchangée.
    assert model_utils.resolve_model_uri_for_registry(original) == original


def test_resolve_model_uri_for_registry_keeps_uri_when_run_or_name_missing(monkeypatch) -> None:
    fake = _FakeClient(_FakeLoggedModel(source_run_id=None, name="xgboost_tuned"))
    monkeypatch.setattr(model_utils, "MlflowClient", lambda: fake)
    original = "models:/m-abc123"
    assert model_utils.resolve_model_uri_for_registry(original) == original


# ── load_champion_or_fail ───────────────────────────────────────────────


def test_load_champion_or_fail_returns_loaded_model(monkeypatch) -> None:
    sentinel = object()
    fake_pyfunc = types.SimpleNamespace(load_model=lambda uri: sentinel)
    monkeypatch.setattr(model_utils.mlflow, "pyfunc", fake_pyfunc)
    assert model_utils.load_champion_or_fail("sms-spam-classifier") is sentinel


def test_load_champion_or_fail_raises_runtime_error(monkeypatch) -> None:
    def _raise(uri: str):
        raise RuntimeError("registry down")

    fake_pyfunc = types.SimpleNamespace(load_model=_raise)
    monkeypatch.setattr(model_utils.mlflow, "pyfunc", fake_pyfunc)
    with pytest.raises(RuntimeError, match="07_registry_promotion"):
        model_utils.load_champion_or_fail("sms-spam-classifier")
