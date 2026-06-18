from __future__ import annotations

import json
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from shared.mlflow_setup import get_mode, get_model_name, init_mlflow
from src.data import load_sms_data
from src.features import build_tfidf, extract_manual_features

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "jobs"


@dataclass
class PreparedDataset:
    feature_set: str
    feature_names: list[str]
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray


def parse_job_args(argv: list[str] | None = None) -> dict[str, str]:
    args = argv if argv is not None else sys.argv[1:]
    parsed: dict[str, str] = {}
    for arg in args:
        if "=" in arg:
            key, value = arg.split("=", 1)
            parsed[key.strip().lstrip("-")] = value.strip()
        elif arg.startswith("--"):
            parsed[arg[2:]] = "true"
    return parsed


def as_bool(value: str | bool | None, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def as_int(value: str | None, default: int) -> int:
    return int(value) if value is not None else default


def as_float(value: str | None, default: float) -> float:
    return float(value) if value is not None else default


def resolve_output_dir(path: str | None = None) -> Path:
    output_dir = Path(path) if path else DEFAULT_OUTPUT_DIR
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def save_json(payload: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def dataframe_from_matrix(matrix: np.ndarray, feature_names: list[str]) -> pd.DataFrame:
    return pd.DataFrame(matrix, columns=feature_names)


def init_job_mlflow(mode: str | None = None) -> str:
    return init_mlflow(mode=mode)


def prepare_dataset(
    feature_set: str = "tfidf_manual",
    *,
    max_features: int = 3000,
    test_size: float = 0.2,
    random_state: int = 42,
    sample_frac: float | None = None,
) -> PreparedDataset:
    df = load_sms_data()

    if sample_frac is not None and 0 < sample_frac < 1:
        df = df.sample(frac=sample_frac, random_state=random_state).reset_index(drop=True)

    encoder = LabelEncoder()
    df["label_encoded"] = encoder.fit_transform(df["label"])

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df["label_encoded"],
    )

    X_train_tfidf, X_test_tfidf, vectorizer = build_tfidf(
        train_df["text"],
        test_df["text"],
        max_features=max_features,
    )
    tfidf_names = vectorizer.get_feature_names_out().tolist()

    if feature_set == "tfidf":
        X_train = X_train_tfidf
        X_test = X_test_tfidf
        feature_names = tfidf_names
    elif feature_set == "tfidf_manual":
        manual_train = extract_manual_features(train_df)
        manual_test = extract_manual_features(test_df)
        X_train = np.hstack([X_train_tfidf, manual_train.to_numpy()])
        X_test = np.hstack([X_test_tfidf, manual_test.to_numpy()])
        feature_names = tfidf_names + manual_train.columns.tolist()
    else:
        raise ValueError(f"feature_set inconnu: {feature_set!r}")

    return PreparedDataset(
        feature_set=feature_set,
        feature_names=feature_names,
        train_df=train_df.reset_index(drop=True),
        test_df=test_df.reset_index(drop=True),
        X_train=np.asarray(X_train),
        X_test=np.asarray(X_test),
        y_train=train_df["label_encoded"].to_numpy(),
        y_test=test_df["label_encoded"].to_numpy(),
    )


def set_task_value(key: str, value: str) -> None:
    os.environ[f"MLFLOW_DEMO_TASK_{key.upper()}"] = value
    try:
        from pyspark.dbutils import DBUtils
        from pyspark.sql import SparkSession

        spark = SparkSession.getActiveSession()
        if spark is None:
            return
        dbutils = DBUtils(spark)
        dbutils.jobs.taskValues.set(key=key, value=value)
    except Exception as exc:
        logger.debug("taskValues.set indisponible hors Databricks (%s)", exc)
        return


def resolve_model_uri(model_name: str | None = None, alias: str = "champion") -> str:
    model_name = model_name or get_model_name()
    client = mlflow.MlflowClient()

    try:
        # Vérifie que l'alias existe (lève si absent) ; on retourne l'URI alias.
        client.get_model_version_by_alias(name=model_name, alias=alias)
        return f"models:/{model_name}@{alias}"
    except Exception as exc:
        logger.debug("Alias %r introuvable pour %r (%s) — fallback search_runs", alias, model_name, exc)

    runs = mlflow.search_runs(
        filter_string="metrics.test_f1 > 0",
        order_by=["metrics.test_f1 DESC"],
        max_results=20,
    )
    if runs.empty:
        raise RuntimeError("Aucun run avec métrique test_f1 n'a été trouvé pour recharger un modèle")

    for _, row in runs.iterrows():
        run_id = row["run_id"]
        try:
            client.download_artifacts(run_id, "model/MLmodel")
            return f"runs:/{run_id}/model"
        except Exception as exc:
            logger.debug("Run %s sans artifact model/ exploitable (%s)", run_id, exc)
            continue

    raise RuntimeError("Aucun artifact 'model/' exploitable trouvé dans les meilleurs runs")


def job_summary_base(job_name: str, mode: str | None = None) -> dict[str, Any]:
    return {
        "job_name": job_name,
        "mode": mode or get_mode(),
        "model_name": get_model_name(),
    }
