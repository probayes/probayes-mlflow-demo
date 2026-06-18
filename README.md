# MLflow Demo

Monorepo de démonstration MLflow pour Data Scientists, organisé en **deux démos** :

- **`classic-ml/`** — démo MLflow « classique » (SMS spam) en **3 modes** et **3 parcours** :
  tracking, comparaison, validation, registry, serving et monitoring.
- **`genai-rag/`** — démo **GenAI / RAG** avec tracing LLM, évaluation LLM-as-judge et monitoring RAG. **À venir.**

La logique de configuration (`init_mlflow()` + `settings.yaml`) est commune aux deux démos
dans `shared/`.

## Présentation

![Matrice de compatibilité modes × étapes](docs/matrice.png)

**[Voir les slides complets →](https://probayes.github.io/probayes-mlflow-demo/)**

Cette démo a été construite comme une introduction centrée sur **MLflow** : tracking, comparaison, validation, registry, serving et monitoring, sur un use case SMS spam/ham.

## Démarrage rapide

### Local

```cmd
uv sync
.venv\Scripts\python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Puis ouvrir `http://localhost:5000`.

> **Note :** le projet versionne `pyproject.toml` et `uv.lock`. Le venv `.venv/` reste local et ne doit pas être commité.

## Parcours

| Parcours | Notebooks | Ce que montre la démo            |
| -------- | --------- | -------------------------------- |
| `EXP`    | 01 → 05   | tracking, comparaison, sélection |
| `VAL`    | 01 → 07   | validation et registry           |
| `PROD`   | 01 → 09   | serving, monitoring, retraining  |

## Modes

| Mode         | Usage                                    | Préparation                    |
| ------------ | ---------------------------------------- | ------------------------------ |
| `local`      | démo solo, zéro infra                    | `uv sync` puis `mlflow ui`     |
| `server`     | UI et tracking partagés                  | voir `docs/mode-server.md`     |
| `databricks` | tracking, registry et serving Databricks | voir `docs/mode-databricks.md` |

## Configuration du mode

Le fichier `shared/settings.yaml` définit le mode actif (`local`, `server`, `databricks`).
Il n'est **pas versionné** (listé dans `.gitignore`).

Au premier lancement, il est automatiquement créé depuis `shared/settings.example.yaml`
avec `mode: local`. Vous pouvez l'éditer ensuite sans impacter le repo.

## Dataset

Le dataset de démonstration `classic-ml/data/sms_spam.csv` est **versionné dans le repo**.

Le projet peut donc être exécuté en mode `local` **sans accès Databricks**.

Pour régénérer le CSV depuis Databricks si besoin :

```cmd
python scripts\extract_sms_dataset.py
```

## Notebooks

### Démo classic-ml (SMS spam)

| #   | Notebook            | Fonctionnalité MLflow principale                               |
| --- | ------------------- | -------------------------------------------------------------- |
| 00  | Setup               | configuration du mode et UI locale                             |
| 01  | Exploration         | `log_input`, `log_figure`, `log_table`                         |
| 02  | Premiers modèles    | autolog vs logging manuel                                      |
| 03  | Feature engineering | nested runs                                                    |
| 04  | Tuning              | Optuna + MLflow callback                                       |
| 05  | Comparaison         | `search_runs()`, `search_logged_models()`, `models.evaluate()` |
| 06  | Validation          | quality gates                                                  |
| 07  | Registry            | versions, aliases, promotion                                   |
| 08  | Serving             | chargement direct, REST, Docker, Databricks                    |
| 09  | Monitoring          | drift, métriques, retraining                                   |

### Démo genai-rag

**À venir** — voir `genai-rag/README.md`.

### Compatibilité par mode

Les notebooks NB01 à NB06 fonctionnent dans tous les modes (local, server, Databricks). À partir de NB07 (registry, serving, monitoring), Databricks apporte sa pleine valeur : Unity Catalog, endpoints managés, dashboards de monitoring intégrés.

## Jobs et ressources

Le repo contient aussi une couche exécutable au-dessus des notebooks :

- `classic-ml/src/jobs/` : jobs Python packagés
- `classic-ml/resources/` : pipelines Databricks Asset Bundles
- `tests/` : smoke tests et tests unitaires

## Structure utile

```text
mlflow-demo/
├── shared/                 # commun aux deux démos (init_mlflow, settings)
├── classic-ml/             # démo MLflow « classique » (SMS spam)
│   ├── data/
│   ├── notebooks/          # 00..09
│   ├── resources/          # Databricks Asset Bundles
│   └── src/
├── genai-rag/              # démo GenAI / RAG — à venir
├── docs/
│   ├── index.html          # slides Reveal.js (GitHub Pages)
│   └── matrice.png         # matrice modes × étapes (README)
├── scripts/
├── tests/
├── databricks.yml
├── docker-compose.yml
├── pyproject.toml
├── requirements-gpu.txt
└── uv.lock
```

## Credits

This work was realised by members of [Probayes](https://www.probayes.com/).
