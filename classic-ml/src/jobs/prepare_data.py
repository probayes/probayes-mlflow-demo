from __future__ import annotations

from pathlib import Path

from src.jobs.common import (
    as_float,
    as_int,
    job_summary_base,
    parse_job_args,
    prepare_dataset,
    resolve_output_dir,
    save_json,
)


def run_prepare_dataset_job(**overrides: str) -> dict[str, object]:
    params = {**parse_job_args(), **{k: str(v) for k, v in overrides.items() if v is not None}}
    feature_set = params.get("feature_set", "tfidf_manual")
    max_features = as_int(params.get("max_features"), 3000)
    sample_frac = params.get("sample_frac")
    output_dir = resolve_output_dir(params.get("output_dir"))

    prepared = prepare_dataset(
        feature_set=feature_set,
        max_features=max_features,
        sample_frac=as_float(sample_frac, 1.0) if sample_frac is not None else None,
    )

    summary = {
        **job_summary_base("prepare_dataset"),
        "feature_set": feature_set,
        "train_rows": int(prepared.train_df.shape[0]),
        "test_rows": int(prepared.test_df.shape[0]),
        "feature_count": int(len(prepared.feature_names)),
    }
    save_json(summary, Path(output_dir) / "prepare_dataset_summary.json")
    return summary


def main() -> None:
    summary = run_prepare_dataset_job()
    print(summary)


if __name__ == "__main__":
    main()
