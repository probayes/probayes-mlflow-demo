"""Data loading utilities — works in all modes."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DEFAULT_SMS_SPAM_TABLE = "probayes.slv_sms.spam_training"


def _normalize_sms_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize dataset columns to the canonical `label` / `text` schema."""
    col_map = {}
    for col in df.columns:
        lower = col.strip().lower()
        if lower in ("v1", "label", "class"):
            col_map[col] = "label"
        elif lower in ("v2", "text", "texte", "message", "sms"):
            col_map[col] = "text"

    df = df.rename(columns=col_map)

    if "label" not in df.columns or "text" not in df.columns:
        raise ValueError(f"Expected 'label' and 'text' columns, got: {list(df.columns)}")

    df = df[["label", "text"]].dropna()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["text"] = df["text"].astype(str)
    return df


def load_sms_data(path: str | Path | None = None, use_spark: bool = False) -> pd.DataFrame:
    """Load SMS spam dataset from CSV or from the Databricks Delta table.

    Args:
        path: Path to CSV file. If None, looks for data/sms_spam.csv
              relative to project root. When `use_spark=True`, a string path is
              interpreted as a Spark table identifier.
        use_spark: If True, loads the dataset from Spark using the Delta table
            `probayes.slv_sms.spam_training` by default.

    Returns:
        DataFrame with columns: label (str), text (str)
    """
    if use_spark:
        try:
            from pyspark.sql import SparkSession
        except ImportError as exc:
            raise RuntimeError(
                "Spark est requis pour load_sms_data(use_spark=True). " "Exécuter dans Databricks ou installer pyspark."
            ) from exc

        spark = SparkSession.getActiveSession()
        if spark is None:
            spark = SparkSession.builder.getOrCreate()

        table_name = str(path) if path is not None else DEFAULT_SMS_SPAM_TABLE
        return _normalize_sms_columns(spark.table(table_name).toPandas())

    if path is None:
        path = Path(__file__).resolve().parent.parent / "data" / "sms_spam.csv"
    else:
        path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}.\n"
            "Le fichier data/sms_spam.csv devrait normalement être versionné dans le repo.\n"
            "Si besoin, régénérer avec : python scripts/extract_sms_dataset.py\n"
            "Ou remplacer le fichier depuis le dataset UCI SMS Spam Collection."
        )

    df = pd.read_csv(path, encoding="utf-8")
    return _normalize_sms_columns(df)
