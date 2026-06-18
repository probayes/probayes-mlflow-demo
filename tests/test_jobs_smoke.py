from __future__ import annotations

from src.jobs.monitoring import run_monitoring_job
from src.jobs.prepare_data import run_prepare_dataset_job
from src.jobs.smoke_tests import run_smoke_suite
from src.jobs.training import run_training_job


def test_prepare_dataset_job_returns_summary() -> None:
    summary = run_prepare_dataset_job(feature_set="tfidf_manual", max_features="128", sample_frac="0.05")
    assert summary["feature_set"] == "tfidf_manual"
    assert summary["feature_count"] > 0
    assert summary["train_rows"] > 0


def test_smoke_suite_passes_on_small_sample() -> None:
    summary = run_smoke_suite(feature_set="tfidf_manual", max_features="128", sample_frac="0.05")
    assert summary["all_checks_passed"] is True


def test_training_job_logs_model_without_registry(tmp_path) -> None:
    summary = run_training_job(
        feature_set="tfidf_manual",
        max_features="128",
        sample_frac="0.10",
        n_estimators="10",
        max_depth="4",
        register_model="false",
        output_dir=str(tmp_path),
        run_name="pytest_training_job",
    )
    assert summary["test_accuracy"] >= 0.0
    assert summary["test_f1"] >= 0.0
    assert str(summary["model_uri"]).startswith("models:/") or str(summary["model_uri"]).startswith("runs:/")


def test_monitoring_job_detects_drift_from_predictions_csv(tmp_path) -> None:
    predictions = tmp_path / "predictions.csv"
    predictions.write_text(
        "label,text,prediction,label_encoded,is_correct\n" "ham,hello,1,0,False\n" "spam,buy now,0,1,False\n",
        encoding="utf-8",
    )
    summary = run_monitoring_job(
        predictions_path=str(predictions),
        threshold_accuracy="0.90",
        output_dir=str(tmp_path),
    )
    assert summary["status"] == "drift_detected"
