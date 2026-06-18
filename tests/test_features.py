from __future__ import annotations

from src.data import load_sms_data
from src.features import build_tfidf, extract_manual_features

EXPECTED_MANUAL_COLUMNS = [
    "text_length",
    "word_count",
    "uppercase_ratio",
    "digit_count",
    "special_char_count",
    "has_url",
    "exclamation_count",
]


def test_extract_manual_features_has_expected_columns() -> None:
    df = load_sms_data().head(5)
    features = extract_manual_features(df)
    assert list(features.columns) == EXPECTED_MANUAL_COLUMNS
    assert features.shape[0] == 5


def test_build_tfidf_returns_train_and_test_matrices() -> None:
    df = load_sms_data().head(20)
    x_train, x_test, vectorizer = build_tfidf(df["text"].iloc[:10], df["text"].iloc[10:], max_features=64)
    assert x_train.shape[0] == 10
    assert x_test.shape[0] == 10
    assert x_train.shape[1] == x_test.shape[1]
    assert len(vectorizer.get_feature_names_out()) <= 64
