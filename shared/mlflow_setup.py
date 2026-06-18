"""MLflow setup — switch automatique local / server / databricks.

Usage dans un notebook ou script :
    from shared.mlflow_setup import init_mlflow
    init_mlflow()  # lit shared/settings.yaml et configure MLflow
"""

from __future__ import annotations

import os
from pathlib import Path
from textwrap import dedent

import mlflow
import yaml


def _is_native_databricks_runtime() -> bool:
    """Return True when running inside a Databricks notebook runtime."""
    return bool(os.getenv("DATABRICKS_RUNTIME_VERSION", "").strip())


def _dotenv_candidates() -> list[Path]:
    """Return dotenv candidates in priority order."""
    candidates: list[Path] = []

    explicit = os.getenv("MLFLOW_DEMO_ENV_FILE", "").strip()
    if explicit:
        candidates.append(Path(explicit).expanduser())

    candidates.append(Path.home() / ".mlflow-demo" / "databricks.env")
    candidates.append(Path(__file__).resolve().parent.parent / ".env")

    unique: list[Path] = []
    seen: set[str] = set()
    for path in candidates:
        resolved = str(path)
        if resolved not in seen:
            unique.append(path)
            seen.add(resolved)
    return unique


def _load_dotenv() -> None:
    """Load simple dotenv files without overriding explicit environment variables."""
    for env_path in _dotenv_candidates():
        if not env_path.exists():
            continue

        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()

            key, sep, value = line.partition("=")
            if not sep:
                continue

            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and value:
                os.environ.setdefault(key, value)


def _resolve_mode(settings: dict, explicit_mode: str | None = None) -> str:
    """Resolve the active MLflow mode for the current runtime."""
    env_mode = os.getenv("MLFLOW_MODE", "").strip().lower()
    settings_mode = str(settings.get("mode", "local")).strip().lower()

    if explicit_mode:
        return explicit_mode
    if env_mode:
        return env_mode
    if _is_native_databricks_runtime():
        return "databricks"
    return settings_mode or "local"


def _configure_run_contexts(mode: str) -> None:
    """Disable Databricks run-context discovery outside Databricks mode.

    The VS Code Databricks extension and Databricks Connect can make MLflow think
    it should resolve Databricks notebook / command metadata even for local runs.
    In local or shared-server modes, that may block `mlflow.start_run()` while it
    tries to reach a remote cluster. We keep those providers only in Databricks mode.
    """
    from mlflow.tracking.context import registry as context_registry
    from mlflow.tracking.context.databricks_cluster_context import DatabricksClusterRunContext
    from mlflow.tracking.context.databricks_command_context import DatabricksCommandRunContext
    from mlflow.tracking.context.databricks_job_context import DatabricksJobRunContext
    from mlflow.tracking.context.databricks_notebook_context import DatabricksNotebookRunContext
    from mlflow.tracking.context.databricks_repo_context import DatabricksRepoRunContext

    databricks_contexts = [
        DatabricksNotebookRunContext,
        DatabricksJobRunContext,
        DatabricksClusterRunContext,
        DatabricksCommandRunContext,
        DatabricksRepoRunContext,
    ]

    if not hasattr(context_registry, "_mlflow_demo_original_resolve_tags"):
        context_registry._mlflow_demo_original_resolve_tags = context_registry.resolve_tags

    original_resolve_tags = context_registry._mlflow_demo_original_resolve_tags

    if mode == "databricks":
        context_registry.resolve_tags = original_resolve_tags
        return

    def resolve_tags_without_databricks(tags=None, ignore=None):
        ignored = list(ignore or []) + databricks_contexts
        return original_resolve_tags(tags=tags, ignore=ignored)

    context_registry.resolve_tags = resolve_tags_without_databricks


def _load_settings() -> dict:
    """Load settings.yaml from the shared/ directory.

    Si settings.yaml est absent, il est automatiquement copié depuis
    settings.example.yaml (mode: local par défaut). Cela permet à un
    nouvel utilisateur de cloner le repo et de démarrer sans configuration.
    """
    config_dir = Path(__file__).resolve().parent
    config_path = config_dir / "settings.yaml"

    if not config_path.exists():
        example_path = config_dir / "settings.example.yaml"
        if not example_path.exists():
            # Fallback legacy : ancien emplacement project root/config/
            example_path = config_dir.parent / "config" / "settings.example.yaml"
        if example_path.exists():
            import shutil

            shutil.copy(example_path, config_path)
            print(
                f"[mlflow_setup] settings.yaml absent — copié depuis settings.example.yaml\n"
                f"  → {config_path}\n"
                f"  Mode par défaut : local. Modifier shared/settings.yaml pour changer."
            )
        else:
            raise FileNotFoundError(
                "Fichier de configuration introuvable : shared/settings.yaml\n"
                "Attendu : shared/settings.example.yaml comme modèle."
            )

    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _prepare_databricks_auth() -> None:
    """Prefer project-local env auth and bypass malformed user ~/.databrickscfg files.

    If DATABRICKS_HOST and DATABRICKS_TOKEN are available, create a minimal local
    config file and point Databricks tooling to it. This avoids parser errors such as
    DuplicateSectionError coming from an unrelated global ~/.databrickscfg.
    """
    host = os.getenv("DATABRICKS_HOST", "").strip()
    token = os.getenv("DATABRICKS_TOKEN", "").strip()
    if not host or not token:
        return

    project_root = Path(__file__).resolve().parent.parent
    cfg_path = project_root / ".databrickscfg.local"
    cfg_path.write_text(
        dedent(
            f"""
            [DEFAULT]
            host = {host}
            token = {token}
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    os.environ["DATABRICKS_CONFIG_FILE"] = str(cfg_path)
    os.environ.setdefault("DATABRICKS_CONFIG_PROFILE", "DEFAULT")


def _get_databricks_username() -> str | None:
    """Return the current Databricks username/email if available."""
    for key in ("DATABRICKS_USERNAME", "DATABRICKS_USER", "DATABRICKS_EMAIL"):
        value = os.getenv(key, "").strip()
        if value:
            return value

    if _is_native_databricks_runtime():
        try:
            from databricks.sdk import WorkspaceClient

            me = WorkspaceClient().current_user.me()
            return getattr(me, "user_name", None)
        except Exception:
            return None

    host = os.getenv("DATABRICKS_HOST", "").strip()
    token = os.getenv("DATABRICKS_TOKEN", "").strip()
    if not host or not token:
        return None

    try:
        from databricks.sdk import WorkspaceClient

        me = WorkspaceClient(host=host, token=token).current_user.me()
        return getattr(me, "user_name", None)
    except Exception:
        return None


def _normalize_databricks_experiment_path(path: str) -> str:
    """Return a Databricks workspace experiment path with a leading slash."""
    normalized = path.strip()
    if not normalized:
        return normalized
    return "/" + normalized.lstrip("/")


def _resolve_experiment_name(settings: dict, mode: str) -> str:
    """Resolve the effective experiment name/path for the active mode."""
    configured = os.getenv("MLFLOW_EXPERIMENT_NAME") or settings.get("experiment", {}).get(
        "name", "/mlflow-demo-sms-spam"
    )

    if mode != "databricks":
        return configured

    explicit_path = os.getenv("DATABRICKS_EXPERIMENT_PATH", "").strip()
    if explicit_path:
        return _normalize_databricks_experiment_path(explicit_path)

    if configured.startswith(("/Users/", "/Shared/")):
        return _normalize_databricks_experiment_path(configured)

    username = _get_databricks_username()
    if username:
        suffix = configured.lstrip("/") or "mlflow-demo-sms-spam"
        return _normalize_databricks_experiment_path(f"/Users/{username}/{suffix}")

    return _normalize_databricks_experiment_path(configured)


def _ensure_databricks_experiment(experiment_name: str) -> str:
    """Get or create a Databricks experiment and return its ID.

    On some MLflow/Databricks combinations, `mlflow.set_experiment(path)` may fail
    when creating a workspace experiment by absolute path even if the provided path
    is correct. Creating / resolving the experiment through the Databricks SDK and
    then activating it by `experiment_id` avoids that issue reliably.
    """
    from databricks.sdk import WorkspaceClient
    from databricks.sdk.errors import ResourceAlreadyExists, ResourceDoesNotExist

    workspace = WorkspaceClient()

    try:
        response = workspace.experiments.get_by_name(experiment_name)
        experiment = getattr(response, "experiment", None)
        experiment_id = getattr(experiment, "experiment_id", None)
        if experiment_id:
            return experiment_id
    except ResourceDoesNotExist:
        pass

    try:
        response = workspace.experiments.create_experiment(experiment_name)
        experiment_id = getattr(response, "experiment_id", None)
        if experiment_id:
            return experiment_id
    except ResourceAlreadyExists:
        pass

    response = workspace.experiments.get_by_name(experiment_name)
    experiment = getattr(response, "experiment", None)
    experiment_id = getattr(experiment, "experiment_id", None)
    if experiment_id:
        return experiment_id

    raise RuntimeError(f"Impossible de résoudre l'expérience Databricks: {experiment_name}")


def init_mlflow(mode: str | None = None) -> str:
    """Initialize MLflow tracking for the specified mode.

    Args:
        mode: "local", "server", or "databricks". If None, reads from
              MLFLOW_MODE env var, then settings.yaml.

    Returns:
        The active tracking URI.
    """
    native_databricks_runtime = _is_native_databricks_runtime()
    if not native_databricks_runtime:
        _load_dotenv()

    settings = _load_settings()
    explicit_mode = mode.strip().lower() if isinstance(mode, str) and mode.strip() else None
    mode = _resolve_mode(settings, explicit_mode)

    _configure_run_contexts(mode)

    # Avoid logging environment variables such as Databricks credentials into demo models.
    os.environ.setdefault("MLFLOW_RECORD_ENV_VARS_IN_MODEL_LOGGING", "false")

    if mode == "local":
        raw_uri = settings["local"]["tracking_uri"]
        project_root = Path(__file__).resolve().parent.parent
        if raw_uri.startswith("sqlite:"):
            # Resolve relative sqlite path to project root
            # e.g. "sqlite:///mlflow.db" → "sqlite:///C:/.../mlflow.db"
            prefix, _, db_path = raw_uri.partition("///")
            if db_path and not Path(db_path).is_absolute():
                tracking_uri = f"sqlite:///{(project_root / db_path).as_posix()}"
            else:
                tracking_uri = raw_uri
        elif not raw_uri.startswith(("http://", "https://", "databricks", "file://")):
            # Legacy file:// URI for backward compat
            tracking_uri = (project_root / raw_uri.lstrip("./\\")).as_uri()
        else:
            tracking_uri = raw_uri
    elif mode == "server":
        tracking_uri = settings["server"]["tracking_uri"]
    elif mode == "databricks":
        if native_databricks_runtime:
            tracking_uri = mlflow.get_tracking_uri()
        else:
            tracking_uri = settings["databricks"]["tracking_uri"]
            _prepare_databricks_auth()
    else:
        raise ValueError(f"Mode inconnu: {mode!r}. Utiliser: local, server, databricks")

    if not (mode == "databricks" and native_databricks_runtime):
        mlflow.set_tracking_uri(tracking_uri)

    experiment_name = _resolve_experiment_name(settings, mode)
    if mode == "databricks":
        experiment_id = _ensure_databricks_experiment(experiment_name)
        mlflow.set_experiment(experiment_id=experiment_id)
    else:
        mlflow.set_experiment(experiment_name)

    print(f"MLflow configuré — mode={mode}, tracking_uri={tracking_uri}")
    print(f"Experiment: {experiment_name}")
    return tracking_uri


def get_model_name(mode: str | None = None) -> str:
    """Return the model name from settings, mode-aware.

    In databricks mode, returns ``model.databricks_name`` if set (Unity Catalog 3-level
    name required), otherwise falls back to ``model.name``.
    """
    if not _is_native_databricks_runtime():
        _load_dotenv()

    settings = _load_settings()
    explicit_mode = mode.strip().lower() if isinstance(mode, str) and mode.strip() else None
    current_mode = _resolve_mode(settings, explicit_mode)

    model_cfg = settings.get("model", {})
    if current_mode == "databricks":
        return model_cfg.get("databricks_name") or model_cfg.get("name", "sms-spam-classifier")
    return model_cfg.get("name", "sms-spam-classifier")


def get_experiment_name(mode: str | None = None) -> str:
    """Return the effective experiment name/path for the active mode."""
    if not _is_native_databricks_runtime():
        _load_dotenv()

    settings = _load_settings()
    explicit_mode = mode.strip().lower() if isinstance(mode, str) and mode.strip() else None
    current_mode = _resolve_mode(settings, explicit_mode)
    return _resolve_experiment_name(settings, current_mode)


def get_mode() -> str:
    """Return the current mode."""
    if not _is_native_databricks_runtime():
        _load_dotenv()

    settings = _load_settings()
    return _resolve_mode(settings)
