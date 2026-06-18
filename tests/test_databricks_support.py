from __future__ import annotations

import sys
import types

import pandas as pd

from shared import mlflow_setup
from src.data import DEFAULT_SMS_SPAM_TABLE, load_sms_data


def test_load_sms_data_use_spark_reads_default_delta_table(monkeypatch) -> None:
    pdf = pd.DataFrame({"label": ["ham", "spam"], "texte": ["hello", "buy now"]})

    class FakeSpark:
        def table(self, name: str):
            assert name == DEFAULT_SMS_SPAM_TABLE
            return types.SimpleNamespace(toPandas=lambda: pdf.copy())

    class FakeSparkSession:
        builder = types.SimpleNamespace(getOrCreate=lambda: FakeSpark())

        @staticmethod
        def getActiveSession():
            return FakeSpark()

    fake_pyspark = types.ModuleType("pyspark")
    fake_sql = types.ModuleType("pyspark.sql")
    fake_sql.SparkSession = FakeSparkSession

    monkeypatch.setitem(sys.modules, "pyspark", fake_pyspark)
    monkeypatch.setitem(sys.modules, "pyspark.sql", fake_sql)

    df = load_sms_data(use_spark=True)

    assert list(df.columns) == ["label", "text"]
    assert df.to_dict(orient="records") == [
        {"label": "ham", "text": "hello"},
        {"label": "spam", "text": "buy now"},
    ]


def test_init_mlflow_native_databricks_skips_dotenv_and_tracking_uri(monkeypatch) -> None:
    monkeypatch.setenv("DATABRICKS_RUNTIME_VERSION", "15.4")
    monkeypatch.delenv("MLFLOW_MODE", raising=False)

    flags = {"dotenv_called": False}
    tracking_calls: list[str] = []
    experiment_calls: list[tuple[tuple, dict]] = []

    monkeypatch.setattr(mlflow_setup, "_load_dotenv", lambda: flags.__setitem__("dotenv_called", True))
    monkeypatch.setattr(
        mlflow_setup,
        "_load_settings",
        lambda: {
            "mode": "local",
            "local": {"tracking_uri": "sqlite:///mlflow.db"},
            "server": {"tracking_uri": "http://localhost:5000"},
            "databricks": {"tracking_uri": "databricks"},
            "experiment": {"name": "/mlflow-demo-sms-spam"},
        },
    )
    monkeypatch.setattr(mlflow_setup, "_configure_run_contexts", lambda mode: None)
    monkeypatch.setattr(
        mlflow_setup,
        "_resolve_experiment_name",
        lambda settings, mode: "/Users/test.user@probayes.com/mlflow-demo-sms-spam",
    )
    monkeypatch.setattr(mlflow_setup, "_ensure_databricks_experiment", lambda name: "exp-123")
    monkeypatch.setattr(mlflow_setup.mlflow, "get_tracking_uri", lambda: "databricks")
    monkeypatch.setattr(mlflow_setup.mlflow, "set_tracking_uri", lambda uri: tracking_calls.append(uri))
    monkeypatch.setattr(
        mlflow_setup.mlflow,
        "set_experiment",
        lambda *args, **kwargs: experiment_calls.append((args, kwargs)),
    )

    tracking_uri = mlflow_setup.init_mlflow()

    assert flags["dotenv_called"] is False
    assert tracking_calls == []
    assert experiment_calls == [((), {"experiment_id": "exp-123"})]
    assert tracking_uri == "databricks"


def test_get_mode_prefers_native_databricks_runtime(monkeypatch) -> None:
    monkeypatch.setenv("DATABRICKS_RUNTIME_VERSION", "15.4")
    monkeypatch.delenv("MLFLOW_MODE", raising=False)

    flags = {"dotenv_called": False}
    monkeypatch.setattr(mlflow_setup, "_load_dotenv", lambda: flags.__setitem__("dotenv_called", True))
    monkeypatch.setattr(mlflow_setup, "_load_settings", lambda: {"mode": "local"})

    assert mlflow_setup.get_mode() == "databricks"
    assert flags["dotenv_called"] is False
