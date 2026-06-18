from __future__ import annotations

from pathlib import Path

import mlflow
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from shared.mlflow_setup import get_model_name
from src.jobs.common import (
    as_bool,
    as_float,
    as_int,
    dataframe_from_matrix,
    init_job_mlflow,
    job_summary_base,
    parse_job_args,
    prepare_dataset,
    resolve_output_dir,
    save_json,
    set_task_value,
)


def run_training_job(**overrides: str) -> dict[str, object]:
    params = {**parse_job_args(), **{k: str(v) for k, v in overrides.items() if v is not None}}
    mode = params.get("mode")
    init_job_mlflow(mode=mode)

    feature_set = params.get("feature_set", "tfidf_manual")
    max_features = as_int(params.get("max_features"), 3000)
    sample_frac = params.get("sample_frac")
    n_estimators = as_int(params.get("n_estimators"), 200)
    max_depth = as_int(params.get("max_depth"), 12)
    alias = params.get("alias", "challenger")
    register_model = as_bool(params.get("register_model"), default=True)
    output_dir = resolve_output_dir(params.get("output_dir"))
    run_name = params.get("run_name", "jobs_training_random_forest")

    prepared = prepare_dataset(
        feature_set=feature_set,
        max_features=max_features,
        sample_frac=as_float(sample_frac, 1.0) if sample_frac is not None else None,
    )

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=42,
        n_jobs=-1,
    )

    # Entraîner et prédire sur des DataFrames nommés pour que le modèle enregistre
    # ses feature_names_in_ et corresponde exactement à la signature MLflow loggée.
    X_train_df = dataframe_from_matrix(prepared.X_train, prepared.feature_names)
    X_test_df = dataframe_from_matrix(prepared.X_test, prepared.feature_names)

    input_example = X_test_df.head(5)
    signature = infer_signature(X_train_df.head(20), prepared.y_train[:20])

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags(
            {
                "job": "training",
                "feature_set": feature_set,
                "training_backend": "sklearn_random_forest",
            }
        )
        mlflow.log_params(
            {
                "feature_set": feature_set,
                "max_features": max_features,
                "n_estimators": n_estimators,
                "max_depth": max_depth,
            }
        )

        model.fit(X_train_df, prepared.y_train)
        predictions = model.predict(X_test_df)
        metrics = {
            "test_accuracy": float(accuracy_score(prepared.y_test, predictions)),
            "test_f1": float(f1_score(prepared.y_test, predictions)),
            "test_precision": float(precision_score(prepared.y_test, predictions)),
            "test_recall": float(recall_score(prepared.y_test, predictions)),
        }
        mlflow.log_metrics(metrics)

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            input_example=input_example,
            signature=signature,
            registered_model_name=get_model_name() if register_model else None,
        )

        summary = {
            **job_summary_base("training", mode=mode),
            "run_id": run.info.run_id,
            "feature_set": feature_set,
            **metrics,
            "model_uri": model_info.model_uri,
        }

    client = mlflow.MlflowClient()
    if register_model:
        try:
            versions = list(client.search_model_versions(f"name = '{get_model_name()}'"))
            latest_version = max(int(version.version) for version in versions)
            client.set_registered_model_alias(get_model_name(), alias, str(latest_version))
            summary["registered_version"] = latest_version
            summary["registered_alias"] = alias
            set_task_value("registered_model_alias", alias)
            set_task_value("registered_model_version", str(latest_version))
        except Exception as exc:
            summary["registry_warning"] = str(exc)

    save_json(summary, Path(output_dir) / "training_summary.json")
    set_task_value("trained_run_id", summary["run_id"])
    return summary


def main() -> None:
    summary = run_training_job()
    print(summary)


if __name__ == "__main__":
    main()
