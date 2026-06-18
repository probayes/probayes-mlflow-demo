"""Utilitaires de résolution de model URI pour les notebooks MLflow.

Remplace les 40+ lignes de boilerplate présentes dans les notebooks 05 et 06
pour trouver le meilleur modèle depuis un experiment.

Usage dans un notebook ::

    from src.model_utils import find_best_model_uri, load_champion_or_fail, resolve_model_uri_for_registry

    # Charger le champion via son alias (notebooks 08, 09)
    model = load_champion_or_fail("sms-spam-classifier")

    # Trouver le meilleur run d'un experiment (notebooks 05, 06)
    uri = find_best_model_uri(experiment_name="/mlflow-demo-sms-spam")
"""

from __future__ import annotations

import logging

import mlflow
import mlflow.pyfunc
from mlflow.tracking import MlflowClient

logger = logging.getLogger(__name__)


def find_best_model_uri(
    experiment_name: str,
    metric: str = "test_f1",
    artifact_path: str = "model",
) -> str:
    """Trouver l'URI du meilleur modèle enregistré dans un experiment.

    Stratégie prioritaire (MLflow 3.x) : ``search_logged_models()`` avec tri
    par ``metric`` DESC → retourne ``models:/m-<ID>`` (URI stable).

    Fallback (MLflow 2.x / artifact_path legacy) : ``mlflow.search_runs()``
    trié par ``metric`` DESC, puis construction de l'URI
    ``runs:/<run_id>/<artifact_path>``.

    Args:
        experiment_name: Nom ou chemin de l'experiment MLflow.
        metric:          Métrique de tri (descendant). Par défaut : ``test_f1``.
        artifact_path:   Sous-dossier utilisé dans le fallback ``runs:/``.
                         Par défaut : ``model``.

    Returns:
        URI du meilleur modèle, ex : ``models:/m-abc123...`` (MLflow 3.x)
        ou ``runs:/abc123.../model`` (fallback).

    Raises:
        ValueError: Si l'experiment n'existe pas.
        RuntimeError: Si aucun modèle avec la métrique demandée n'est trouvé.
    """
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise ValueError(
            f"Experiment introuvable : {experiment_name!r}\n"
            "Vérifier que init_mlflow() a été appelé et que les notebooks 02-04 "
            "ont été exécutés au préalable."
        )

    client = MlflowClient()

    # ── Stratégie 1 : MLflow 3.x — search_logged_models ──────────────────
    # Les modèles loggués avec name= (MLflow 3.x) sont stockés sous models:/m-<ID>
    # et non plus sous runs:/<run_id>/<artifact_path>.
    try:
        logged_models = client.search_logged_models(
            experiment_ids=[experiment.experiment_id],
            order_by=[{"field_name": f"metrics.{metric}", "ascending": False}],
            max_results=1,
        )
        if logged_models:
            best = logged_models[0]
            best_score = next((m.value for m in best.metrics if m.key == metric), "N/A")
            model_uri = best.model_uri
            print(
                f"✓ Meilleur modèle : {best.model_id[:8]}... "
                f"(run {best.source_run_id[:8]}...) | {metric}={best_score}"
            )
            print(f"  URI : {model_uri}")
            return model_uri
    except Exception as exc:
        logger.debug("search_logged_models indisponible (%s) — fallback vers search_runs", exc)

    # ── Fallback : MLflow 2.x — search_runs + runs:/ URI ─────────────────
    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=f"metrics.{metric} > 0",
        order_by=[f"metrics.{metric} DESC"],
        max_results=1,
    )

    if runs.empty:
        raise RuntimeError(
            f"Aucun run avec metrics.{metric} > 0 dans l'experiment {experiment_name!r}.\n"
            "Exécuter les notebooks 02 à 04 d'abord pour produire des runs."
        )

    best_run_id = runs.iloc[0]["run_id"]
    best_score = runs.iloc[0].get(f"metrics.{metric}", "N/A")
    model_uri = f"runs:/{best_run_id}/{artifact_path}"

    print(f"✓ Meilleur run : {best_run_id[:8]}... | {metric}={best_score}")
    print(f"  URI : {model_uri}")

    return model_uri


def resolve_model_uri_for_registry(model_uri: str) -> str:
    """Convertir un URI MLflow en URI compatible avec l'enregistrement UC.

    Dans MLflow 3.x, les modèles loggués avec ``name=`` produisent une URI de
    type ``models:/m-<ID>``. Databricks Unity Catalog Model Registry ne supporte
    pas ce format comme *source* lors de ``register_model()`` : la version reste
    indéfiniment en ``PENDING_REGISTRATION``.

    Cette fonction résout l'URI vers le format ``runs:/<run_id>/<model_name>``
    qui est compatible avec UC, en interrogeant l'API Logged Models.

    Args:
        model_uri: URI du modèle (``models:/m-<ID>`` ou ``runs:/.../...``).

    Returns:
        URI compatible UC, ex : ``runs:/abc123.../xgboost_tuned``.
        Retourne l'URI d'origine inchangée si le format n'est pas ``models:/m-``.
    """
    if not model_uri.startswith("models:/m-"):
        return model_uri

    model_id = model_uri.split("/")[-1]
    try:
        client = MlflowClient()
        logged_model = client.get_logged_model(model_id)
        source_run_id = logged_model.source_run_id
        model_name = logged_model.name  # nom passé à log_model(name=...)
        if source_run_id and model_name:
            resolved = f"runs:/{source_run_id}/{model_name}"
            print(f"  [resolve_model_uri_for_registry] {model_uri} → {resolved}")
            return resolved
    except Exception as exc:
        print(f"  [resolve_model_uri_for_registry] impossible de résoudre {model_uri!r}: {exc}")

    # Fallback : retourner l'URI d'origine
    return model_uri


def get_source_run_id(model_uri: str) -> str:
    """Extraire le run_id source d'un model_uri (format runs:/ ou models:/m-...).

    Gère les deux formats :
    - ``models:/m-<ID>`` (MLflow 3.x logged models) → requête MlflowClient
    - ``runs:/<run_id>/...`` (format traditionnel) → parsing de l'URI

    Args:
        model_uri: URI du modèle MLflow.

    Returns:
        run_id source (str) — run MLflow ayant produit ce modèle.

    Raises:
        ValueError: Si le format URI est non reconnu ou si la requête échoue.
    """
    if model_uri.startswith("models:/m-"):
        model_id = model_uri.split("/")[-1]
        try:
            client = MlflowClient()
            logged_model = client.get_logged_model(model_id)
            return logged_model.source_run_id
        except Exception as exc:
            raise ValueError(f"Impossible de résoudre source_run_id pour {model_uri!r}: {exc}") from exc

    if model_uri.startswith("runs:/"):
        parts = model_uri.split("/")
        if len(parts) >= 2 and parts[1]:
            return parts[1]

    raise ValueError(
        f"Format URI non reconnu : {model_uri!r}\n"
        "Formats supportés : 'models:/m-<ID>' (MLflow 3.x) "
        "ou 'runs:/<run_id>/...' (traditionnel)."
    )


def load_champion_or_fail(
    model_name: str,
    alias: str = "champion",
) -> mlflow.pyfunc.PyFuncModel:
    """Charger un modèle depuis le registry via son alias.

    Pas de fallback silencieux. Si le modèle ou l'alias est absent, une
    ``RuntimeError`` explicite est levée pour guider l'utilisateur vers
    le notebook qui doit être exécuté en premier.

    Args:
        model_name: Nom du modèle dans le registry MLflow.
        alias:      Alias à résoudre. Par défaut : ``champion``.

    Returns:
        Modèle MLflow pyfunc chargé.

    Raises:
        RuntimeError: Si le modèle ou l'alias est introuvable.
    """
    model_uri = f"models:/{model_name}@{alias}"
    try:
        model = mlflow.pyfunc.load_model(model_uri)
        print(f"✓ Modèle chargé depuis Registry : {model_uri}")
        return model
    except Exception as exc:
        raise RuntimeError(
            f"Impossible de charger le modèle {model_uri!r}.\n"
            f"Cause : {exc}\n\n"
            f"→ Exécuter le notebook 07_registry_promotion.ipynb pour enregistrer "
            f"le modèle et lui attribuer l'alias '{alias}'."
        ) from exc
