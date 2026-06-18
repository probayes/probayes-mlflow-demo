"""Helpers pour les notebooks — pipeline data-prep mutualisée.

Évite de dupliquer le boilerplate load → encode → split → tfidf →
features manuelles → hstack dans les notebooks 05 à 09.

Chaque notebook reste auto-suffisant : il suffit d'importer cette
fonction au lieu de répéter 10 lignes identiques.
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from src.data import load_sms_data
from src.features import build_tfidf, extract_manual_features


class NotebookData(NamedTuple):
    """Résultat du pipeline data-prep.

    Attributes:
        X_train: Features d'entraînement combinées (TF-IDF + manuelles si activées).
                 None si ``include_train=False``.
        X_test:  Features de test combinées.
        y_train: Labels encodés (0/1) pour l'entraînement.
                 None si ``include_train=False``.
        y_test:  Labels encodés (0/1) pour le test.
        train_df: DataFrame d'entraînement brut (colonnes : label, text, label_encoded).
        test_df:  DataFrame de test brut.
        vectorizer: TfidfVectorizer ajusté sur train_df — utile pour encoder de nouvelles
                    données en serving/monitoring.
    """

    X_train: np.ndarray | None
    X_test: np.ndarray
    y_train: np.ndarray | None
    y_test: np.ndarray
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    vectorizer: object  # TfidfVectorizer


def prepare_notebook_data(
    data_path: str | Path | None = None,
    include_manual_features: bool = True,
    max_features: int = 3000,
    test_size: float = 0.2,
    random_state: int = 42,
    include_train: bool = True,
) -> NotebookData:
    """Préparer les données SMS pour les notebooks MLflow (05 → 09).

    Pipeline : load → encode → split → tfidf → features manuelles → hstack.

    Args:
        data_path: Chemin vers le CSV. Par défaut : ``data/sms_spam.csv``
                   à la racine du projet.
        include_manual_features: Combiner TF-IDF + features artisanales (text_length,
                                 uppercase_ratio, etc.). Désactiver si le modèle chargé
                                 depuis le registry a été entraîné sur TF-IDF seul.
        max_features: Taille du vocabulaire TF-IDF. Doit être identique à la valeur
                      utilisée lors de l'entraînement pour que les dimensions correspondent.
        test_size: Fraction du jeu de test (0.0 – 1.0).
        random_state: Graine aléatoire pour la reproductibilité.
        include_train: Si False, ``X_train`` et ``y_train`` sont None.
                       Utile dans les notebooks qui n'ont besoin que du test set
                       (08_serving, 09_monitoring).

    Returns:
        NotebookData namedtuple avec X_train, X_test, y_train, y_test,
        train_df, test_df, vectorizer.

    Example::

        from src.notebook_helpers import prepare_notebook_data

        data = prepare_notebook_data()
        print(data.X_test.shape)   # (n_test, 3007) avec features manuelles
        print(data.y_test[:5])     # [0, 1, 0, 0, 1]
    """
    # 1. Chargement
    df = load_sms_data(path=data_path)

    # 2. Encodage labels : ham=0, spam=1
    le = LabelEncoder()
    df = df.copy()
    df["label_encoded"] = le.fit_transform(df["label"])

    # 3. Split stratifié
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df["label_encoded"],
    )

    # 4. TF-IDF
    X_train_tfidf, X_test_tfidf, vectorizer = build_tfidf(
        train_df["text"],
        test_df["text"],
        max_features=max_features,
    )

    # build_tfidf retourne des arrays denses, mais on normalise au cas où
    X_train_arr = X_train_tfidf if isinstance(X_train_tfidf, np.ndarray) else np.asarray(X_train_tfidf)
    X_test_arr = X_test_tfidf if isinstance(X_test_tfidf, np.ndarray) else np.asarray(X_test_tfidf)

    # 5. Features manuelles + hstack
    if include_manual_features:
        manual_train = extract_manual_features(train_df).values
        manual_test = extract_manual_features(test_df).values
        X_train_full = np.hstack([X_train_arr, manual_train])
        X_test_full = np.hstack([X_test_arr, manual_test])
    else:
        X_train_full = X_train_arr
        X_test_full = X_test_arr

    y_train = train_df["label_encoded"].values
    y_test = test_df["label_encoded"].values

    return NotebookData(
        X_train=X_train_full if include_train else None,
        X_test=X_test_full,
        y_train=y_train if include_train else None,
        y_test=y_test,
        train_df=train_df.reset_index(drop=True),
        test_df=test_df.reset_index(drop=True),
        vectorizer=vectorizer,
    )
