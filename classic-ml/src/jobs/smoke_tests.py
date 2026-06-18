from __future__ import annotations

from pathlib import Path

from src.jobs.common import (
    as_float,
    as_int,
    init_job_mlflow,
    job_summary_base,
    parse_job_args,
    prepare_dataset,
    resolve_output_dir,
    save_json,
)


def run_smoke_suite(**overrides: str) -> dict[str, object]:
    params = {**parse_job_args(), **{k: str(v) for k, v in overrides.items() if v is not None}}
    mode = params.get("mode")
    init_job_mlflow(mode=mode)

    prepared = prepare_dataset(
        feature_set=params.get("feature_set", "tfidf_manual"),
        max_features=as_int(params.get("max_features"), 256),
        sample_frac=as_float(params.get("sample_frac"), 0.10),
    )
    output_dir = resolve_output_dir(params.get("output_dir"))

    summary = {
        **job_summary_base("smoke_tests", mode=mode),
        "feature_set": prepared.feature_set,
        "train_rows": int(prepared.train_df.shape[0]),
        "test_rows": int(prepared.test_df.shape[0]),
        "feature_count": int(len(prepared.feature_names)),
        "checks": {
            "dataset_non_empty": bool(prepared.train_df.shape[0] > 0 and prepared.test_df.shape[0] > 0),
            "features_non_empty": bool(len(prepared.feature_names) > 0),
            "binary_labels": bool(set(prepared.y_train).issubset({0, 1})),
        },
    }
    summary["all_checks_passed"] = all(summary["checks"].values())
    save_json(summary, Path(output_dir) / "smoke_tests_summary.json")
    return summary


def main() -> None:
    summary = run_smoke_suite()
    print(summary)


if __name__ == "__main__":
    main()
