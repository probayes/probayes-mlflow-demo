"""Tests unitaires pour src/notebook_helpers.py."""

from __future__ import annotations

import numpy as np

from src.notebook_helpers import NotebookData, prepare_notebook_data


def test_prepare_notebook_data_returns_namedtuple() -> None:
    """prepare_notebook_data() doit retourner un NotebookData."""
    data = prepare_notebook_data()
    assert isinstance(data, NotebookData)


def test_shapes_consistent() -> None:
    """X_train/y_train et X_test/y_test doivent avoir des dimensions cohérentes."""
    data = prepare_notebook_data()
    assert data.X_train is not None
    assert data.y_train is not None
    assert data.X_train.shape[0] == data.y_train.shape[0]
    assert data.X_test.shape[0] == data.y_test.shape[0]


def test_feature_count_with_manual_features() -> None:
    """Avec features manuelles, la dimension doit être max_features + 7."""
    max_features = 500
    data = prepare_notebook_data(max_features=max_features, include_manual_features=True)
    # extract_manual_features produit 7 features
    expected_cols = max_features + 7
    assert data.X_test.shape[1] == expected_cols, f"Attendu {expected_cols} features, obtenu {data.X_test.shape[1]}"


def test_feature_count_without_manual_features() -> None:
    """Sans features manuelles, la dimension doit être exactement max_features."""
    max_features = 500
    data = prepare_notebook_data(max_features=max_features, include_manual_features=False)
    assert data.X_test.shape[1] == max_features


def test_labels_binary() -> None:
    """Les labels encodés doivent être binaires (0 = ham, 1 = spam)."""
    data = prepare_notebook_data()
    assert set(np.unique(data.y_test)).issubset({0, 1})
    assert set(np.unique(data.y_train)).issubset({0, 1})


def test_train_test_ratio() -> None:
    """Le ratio train/test doit respecter test_size=0.2 à ±2 %."""
    data = prepare_notebook_data(test_size=0.2)
    n_total = len(data.train_df) + len(data.test_df)
    actual_ratio = len(data.test_df) / n_total
    assert abs(actual_ratio - 0.2) < 0.02


def test_include_train_false() -> None:
    """Avec include_train=False, X_train et y_train doivent être None."""
    data = prepare_notebook_data(include_train=False)
    assert data.X_train is None
    assert data.y_train is None
    # X_test et y_test doivent toujours être présents
    assert data.X_test is not None
    assert data.y_test is not None


def test_vectorizer_is_fitted() -> None:
    """Le vectorizer retourné doit être ajusté (possède vocabulary_)."""
    data = prepare_notebook_data(max_features=200)
    assert hasattr(data.vectorizer, "vocabulary_")
    assert len(data.vectorizer.vocabulary_) > 0


def test_test_df_contains_label_encoded() -> None:
    """train_df et test_df doivent contenir la colonne label_encoded."""
    data = prepare_notebook_data()
    assert "label_encoded" in data.train_df.columns
    assert "label_encoded" in data.test_df.columns


def test_reproducibility() -> None:
    """Deux appels avec le même random_state doivent produire les mêmes données."""
    d1 = prepare_notebook_data(random_state=42, max_features=200)
    d2 = prepare_notebook_data(random_state=42, max_features=200)
    np.testing.assert_array_equal(d1.y_test, d2.y_test)
    np.testing.assert_array_almost_equal(d1.X_test, d2.X_test)
