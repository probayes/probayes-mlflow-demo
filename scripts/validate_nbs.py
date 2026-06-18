from __future__ import annotations

import json
import re
import sys
from pathlib import Path

NOTEBOOKS = [
    "classic-ml/notebooks/00_setup.ipynb",
    "classic-ml/notebooks/01_exploration_donnees.ipynb",
    "classic-ml/notebooks/02_premiers_modeles.ipynb",
    "classic-ml/notebooks/03_feature_engineering.ipynb",
    "classic-ml/notebooks/04_tuning_hyperparametres.ipynb",
    "classic-ml/notebooks/05_comparaison_selection.ipynb",
    "classic-ml/notebooks/06_validation_modele.ipynb",
    "classic-ml/notebooks/07_registry_promotion.ipynb",
    "classic-ml/notebooks/08_serving_inference.ipynb",
    "classic-ml/notebooks/09_monitoring_retraining.ipynb",
]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODE_TABLE_EXCEPTIONS = {"00_setup.ipynb"}

REQUIRED_IMPORTS = {
    "mlflow": re.compile(r"(^|\n)\s*(?:import\s+mlflow\b|from\s+mlflow\s+import\b)", re.MULTILINE),
    "init_mlflow": re.compile(
        r"(^|\n)\s*(?:from\s+shared\.mlflow_setup\s+import\s+[^\n#]*\binit_mlflow\b|import\s+shared\.mlflow_setup\b)",
        re.MULTILINE,
    ),
}

FORBIDDEN_CODE_PATTERNS = {
    "chemin local hardcodé `mlflow.db`": re.compile(r"mlflow\.db", re.IGNORECASE),
    "token hardcodé": re.compile(r"(?i)\b(?:api[_-]?token|token|databricks_token)\b\s*=\s*['\"][^'\"]+['\"]"),
    "password hardcodé": re.compile(r"(?i)\bpassword\b\s*=\s*['\"][^'\"]+['\"]"),
    # Secrets GenAI / Azure — valeur non vide affectée directement dans le code
    "clé Azure OpenAI hardcodée (AZURE_OPENAI_API_KEY)": re.compile(r"AZURE_OPENAI_API_KEY\s*=\s*['\"][^'\"]{4,}['\"]"),
    "clé Azure juge hardcodée (AZURE_API_KEY)": re.compile(r"AZURE_API_KEY\s*=\s*['\"][^'\"]{4,}['\"]"),
    "clé OpenRouter hardcodée (OPENROUTER_API_KEY)": re.compile(r"OPENROUTER_API_KEY\s*=\s*['\"][^'\"]{4,}['\"]"),
    "clé OpenAI hardcodée (sk-...)": re.compile(r"['\"]sk-[A-Za-z0-9]{20,}['\"]"),
    "endpoint Azure affecté en dur dans le code": re.compile(
        r"""['"]\s*https?://[a-zA-Z0-9_-]+\.openai\.azure\.com[^'"]*['"]"""
    ),
}


def _load_notebook(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _cell_source(cell: dict) -> str:
    return "".join(cell.get("source", []))


def _code_source(notebook: dict) -> str:
    return "\n\n".join(_cell_source(cell) for cell in notebook.get("cells", []) if cell.get("cell_type") == "code")


def _validate_required_imports(path: Path, code_source: str) -> list[str]:
    errors: list[str] = []
    for label, pattern in REQUIRED_IMPORTS.items():
        if not pattern.search(code_source):
            errors.append(f"import requis absent dans les cellules de code: {label}")
    return errors


def _validate_forbidden_patterns(path: Path, code_source: str) -> list[str]:
    errors: list[str] = []
    for label, pattern in FORBIDDEN_CODE_PATTERNS.items():
        if pattern.search(code_source):
            errors.append(f"pattern interdit détecté dans une cellule de code: {label}")
    return errors


def _validate_mode_table(path: Path, notebook: dict) -> list[str]:
    if path.name in MODE_TABLE_EXCEPTIONS:
        return []

    cells = notebook.get("cells", [])
    if not cells:
        return ["notebook vide"]

    first_cell = cells[0]
    if first_cell.get("cell_type") != "markdown":
        return ["la première cellule doit être une cellule markdown avec la table de compatibilité des modes"]

    source = _cell_source(first_cell).lower()
    required_snippets = ["| mode |", "|---|", "local", "databricks"]
    if not all(snippet in source for snippet in required_snippets):
        return ["table de compatibilité des modes absente ou incomplète dans la première cellule markdown"]

    if "serveur" not in source and "server" not in source:
        return ["la table de compatibilité doit mentionner le mode serveur / server"]

    return []


def validate_notebook(path: Path) -> list[str]:
    notebook = _load_notebook(path)
    code_source = _code_source(notebook)

    errors: list[str] = []
    errors.extend(_validate_required_imports(path, code_source))
    errors.extend(_validate_forbidden_patterns(path, code_source))
    errors.extend(_validate_mode_table(path, notebook))
    return errors


def main() -> int:
    has_errors = False

    for notebook in NOTEBOOKS:
        path = PROJECT_ROOT / notebook
        try:
            data = _load_notebook(path)
            errors = validate_notebook(path)
        except json.JSONDecodeError as exc:
            has_errors = True
            print(f"ERREUR {notebook} — JSON invalide: {exc}")
            continue
        except FileNotFoundError:
            has_errors = True
            print(f"ERREUR {notebook} — fichier introuvable")
            continue

        if errors:
            has_errors = True
            print(f"ERREUR {notebook} ({len(data['cells'])} cellules)")
            for error in errors:
                print(f"  - {error}")
            continue

        print(f"OK {notebook} ({len(data['cells'])} cellules)")

    if has_errors:
        print("\nValidation notebooks: ECHEC")
        return 1

    print("\nValidation notebooks: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
