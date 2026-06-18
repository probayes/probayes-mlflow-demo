from __future__ import annotations

from pathlib import Path

import mlflow
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src.jobs.common import (
    PROJECT_ROOT,
    as_float,
    init_job_mlflow,
    job_summary_base,
    parse_job_args,
    resolve_output_dir,
    save_json,
    set_task_value,
)

DEFAULT_PREDICTIONS_PATH = Path("outputs") / "jobs" / "batch_predictions.csv"


def run_monitoring_job(**overrides: str) -> dict[str, object]:
    params = {**parse_job_args(), **{k: str(v) for k, v in overrides.items() if v is not None}}
    mode = params.get("mode")
    init_job_mlflow(mode=mode)

    predictions_path = Path(params.get("predictions_path", DEFAULT_PREDICTIONS_PATH))
    if not predictions_path.is_absolute():
        predictions_path = PROJECT_ROOT / predictions_path
    threshold_accuracy = as_float(params.get("threshold_accuracy"), 0.90)
    output_dir = resolve_output_dir(params.get("output_dir"))

    if not predictions_path.exists():
        raise FileNotFoundError(
            f"Fichier de prédictions introuvable: {predictions_path}. Exécuter d'abord le job d'inférence batch."
        )

    prediction_df = pd.read_csv(predictions_path)
    if not {"label_encoded", "prediction"}.issubset(prediction_df.columns):
        raise ValueError("Le fichier de prédictions doit contenir les colonnes 'label_encoded' et 'prediction'")

    y_true = prediction_df["label_encoded"].astype(int)
    y_pred = prediction_df["prediction"].astype(int)
    accuracy = float(accuracy_score(y_true, y_pred))
    status = "drift_detected" if accuracy < threshold_accuracy else "ok"

    metrics = {
        "monitor_accuracy": accuracy,
        "monitor_f1": float(f1_score(y_true, y_pred)),
        "monitor_precision": float(precision_score(y_true, y_pred)),
        "monitor_recall": float(recall_score(y_true, y_pred)),
    }

    with mlflow.start_run(run_name=params.get("run_name", "jobs_monitoring")):
        mlflow.set_tags({"job": "monitoring", "monitoring_status": status})
        mlflow.log_params({"threshold_accuracy": threshold_accuracy, "predictions_path": str(predictions_path)})
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(predictions_path), artifact_path="monitoring_input")

    summary = {
        **job_summary_base("monitoring", mode=mode),
        "predictions_path": str(predictions_path),
        "threshold_accuracy": threshold_accuracy,
        "status": status,
        **metrics,
    }
    save_json(summary, Path(output_dir) / "monitoring_summary.json")
    set_task_value("monitoring_status", status)
    set_task_value("retrain_required", "true" if status == "drift_detected" else "false")
    return summary


def main() -> None:
    summary = run_monitoring_job()
    print(summary)


if __name__ == "__main__":
    main()
