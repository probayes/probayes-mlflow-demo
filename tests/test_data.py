from __future__ import annotations

from src.data import load_sms_data


def test_load_sms_data_returns_expected_columns() -> None:
    df = load_sms_data()
    assert list(df.columns) == ["label", "text"]
    assert not df.empty
    assert set(df["label"].unique()).issubset({"ham", "spam"})
