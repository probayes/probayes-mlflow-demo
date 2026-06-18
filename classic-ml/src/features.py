"""Feature engineering utilities for SMS classification."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


def extract_manual_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract hand-crafted features from SMS text.

    Features:
        - text_length: number of characters
        - word_count: number of words
        - uppercase_ratio: fraction of uppercase characters
        - digit_count: number of digits
        - special_char_count: number of special characters (!?$€£)
        - has_url: whether the text contains a URL
        - exclamation_count: number of '!'
    """
    text = df["text"].fillna("")

    features = pd.DataFrame(index=df.index)
    features["text_length"] = text.str.len()
    features["word_count"] = text.str.split().str.len()

    alpha = text.str.replace(r"[^a-zA-Z]", "", regex=True)
    upper = text.str.replace(r"[^A-Z]", "", regex=True)
    features["uppercase_ratio"] = upper.str.len() / alpha.str.len().replace(0, np.nan)
    features["uppercase_ratio"] = features["uppercase_ratio"].fillna(0)

    features["digit_count"] = text.str.count(r"\d")
    features["special_char_count"] = text.str.count(r"[!?$€£%&*#@]")
    features["has_url"] = text.str.contains(r"http[s]?://|www\.", regex=True).astype(int)
    features["exclamation_count"] = text.str.count(r"!")

    return features


def build_tfidf(
    train_texts: pd.Series,
    test_texts: pd.Series | None = None,
    max_features: int = 5000,
) -> tuple[np.ndarray, np.ndarray | None, TfidfVectorizer]:
    """Build TF-IDF features.

    Returns:
        (X_train, X_test_or_None, fitted_vectorizer)
    """
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        stop_words="english",
        ngram_range=(1, 2),
    )
    X_train = vectorizer.fit_transform(train_texts).toarray()
    X_test = vectorizer.transform(test_texts).toarray() if test_texts is not None else None
    return X_train, X_test, vectorizer
