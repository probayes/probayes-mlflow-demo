from __future__ import annotations

from pathlib import Path

import mlflow
from sklearn.metrics import accuracy_score, f1_score

from shared.mlflow_setup import get_model_name
from src.jobs.common import (
    as_float,
    as_int,
    dataframe_from_matrix,
    init_job_mlflow,
    job_summary_base,
    parse_job_args,
    prepare_dataset,
    resolve_model_uri,
    resolve_output_dir,
    save_json,
    set_task_value,
)

DEFAULT_PREDICTIONS_FILE = "batch_predictions.csv"


def run_batch_inference_job(**overrides: str) -> dict[str, object]:
    params = {**parse_job_args(), **{k: str(v) for k, v in overrides.items() if v is not None}}
    mode = params.get("mode")
    init_job_mlflow(mode=mode)

    feature_set = params.get("feature_set", "tfidf_manual")
    max_features = as_int(params.get("max_features"), 3000)
    sample_frac = params.get("sample_frac")
    alias = params.get("alias", "champion")
    model_uri = params.get("model_uri") or resolve_model_uri(get_model_name(), alias=alias)
    output_dir = resolve_output_dir(params.get("output_dir"))
    output_file = output_dir / params.get("predictions_file", DEFAULT_PREDICTIONS_FILE)

    prepared = prepare_dataset(
        feature_set=feature_set,
        max_features=max_features,
        sample_frac=as_float(sample_frac, 1.0) if sample_frac is not None else None,
    )
    model = mlflow.pyfunc.load_model(model_uri)
    # DataFrame nommé : correspond à la signature loggée (feature_names_in_).
    predictions = model.predict(dataframe_from_matrix(prepared.X_test, prepared.feature_names))

    prediction_df = prepared.test_df[["label", "text"]].copy()
    prediction_df["prediction"] = predictions
    prediction_df["label_encoded"] = prepared.y_test
    prediction_df["is_correct"] = prediction_df["prediction"].astype(int) == prediction_df["label_encoded"]
    prediction_df.to_csv(output_file, index=False, encoding="utf-8")

    metrics = {
        "batch_accuracy": float(accuracy_score(prepared.y_test, predictions)),
        "batch_f1": float(f1_score(prepared.y_test, predictions)),
    }

    with mlflow.start_run(run_name=params.get("run_name", "jobs_batch_inference")):
        mlflow.set_tags({"job": "inference", "feature_set": feature_set, "model_uri": model_uri})
        mlflow.log_params({"feature_set": feature_set, "predictions_file": output_file.name})
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(output_file), artifact_path="batch_predictions")

    summary = {
        **job_summary_base("batch_inference", mode=mode),
        "feature_set": feature_set,
        "model_uri": model_uri,
        "predictions_path": str(output_file),
        "row_count": int(prediction_df.shape[0]),
        **metrics,
    }
    save_json(summary, Path(output_dir) / "inference_summary.json")
    set_task_value("predictions_path", str(output_file))
    return summary


def main() -> None:
    summary = run_batch_inference_job()
    print(summary)


if __name__ == "__main__":
    main()
