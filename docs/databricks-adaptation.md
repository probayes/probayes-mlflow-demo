# Adaptation Databricks des notebooks MLflow Demo

Ce document sert de référence pour expliquer **ce qui change** et **ce qui ne change pas** quand on exécute la démo dans Databricks.

> **En résumé :** le code MLflow reste globalement le même. Les adaptations portent surtout sur l'environnement d'exécution, le chargement des données, le nommage des modèles Unity Catalog et les briques de serving/monitoring propres à la plateforme.

---

## 1. Résolution de chemin et imports

En local, les notebooks reconstruisent le chemin du projet pour rendre `classic-ml/src/` et `shared/` importables. Dans Databricks, deux stratégies sont possibles.

| Élément                               | En local                                                     | Dans Databricks Repos                                   | Avec une wheel installée sur le cluster         |
| ------------------------------------- | ------------------------------------------------------------ | ------------------------------------------------------- | ----------------------------------------------- |
| `PROJECT_ROOT` / `REPO_ROOT`          | Dérivés de `Path.cwd()` (racine `classic-ml/` + racine repo) | Généralement inutile                                    | Inutile pour les imports                        |
| `sys.path.insert(0, ...)`             | Utilisé pour exposer `src/` et `shared/`                     | Souvent inutile                                         | Inutile                                         |
| `from src.xxx import ...`             | Fonctionne après ajustement du `sys.path`                    | Fonctionne nativement si le repo est cloné dans _Repos_ | Fonctionne après installation du package        |
| `from shared.mlflow_setup import ...` | Fonctionne via le repo local                                 | Fonctionne nativement                                   | Fonctionne si la wheel embarque aussi `shared/` |

### Stratégie recommandée pour la démo : Databricks Repos

- Cloner le dépôt Git dans **Databricks Repos**.
- Ouvrir directement les notebooks depuis le repo.
- Garder les imports `from src...` et `from shared...`.
- Supprimer uniquement les hacks de chemin qui deviennent redondants dans un notebook Databricks natif.

### Alternative pour les jobs : wheel Python

Cette stratégie est adaptée aux exécutions industrialisées sur cluster ou Workflows.

1. Construire le package localement.
2. Publier ou copier la wheel.
3. Installer la wheel comme librairie de cluster ou de job.
4. Exécuter ensuite `src/jobs/*` sans dépendre du layout du repo.

```cmd
python -m build
```

> **Recommandation pratique :** pour une démo interactive, privilégier **Repos**. Pour `src/jobs/` et les pipelines automatisés, privilégier la **wheel**.

---

## 2. Données

Le dataset n'est pas chargé de la même manière selon l'environnement.

| Élément                | En local                                  | Dans Databricks                              |
| ---------------------- | ----------------------------------------- | -------------------------------------------- |
| Source principale      | `classic-ml/data/sms_spam.csv`            | Table Delta `probayes.slv_sms.spam_training` |
| Fonction de chargement | `load_sms_data()`                         | `load_sms_data(use_spark=True)`              |
| Type de retour         | `pandas.DataFrame`                        | `pandas.DataFrame` après lecture Spark       |
| Stockage temporaire    | `classic-ml/data/`, `classic-ml/outputs/` | `/tmp/`, volumes ou DBFS selon le besoin     |

Le code source supporte maintenant le chargement Spark :

```python
from src.data import load_sms_data

df = load_sms_data(use_spark=True)
```

### Points à retenir

- La table cible côté Databricks est `probayes.slv_sms.spam_training`.
- La normalisation des colonnes reste identique : la sortie attendue est toujours `label` / `text`.
- Les notebooks qui appellent directement `load_sms_data()` peuvent être adaptés avec un changement minimal.
- Les notebooks `05` à `09` utilisent aujourd'hui `prepare_notebook_data()`. Pour une adaptation Databricks complète, il faudra soit exposer `use_spark` dans ce helper, soit charger la table Delta avant de réappliquer le pipeline de préparation.

> **Attention :** pour la démo, éviter d'écrire des fichiers temporaires persistants dans le repo Databricks. Préférer `/tmp/` ou un emplacement géré par la plateforme.

---

## 3. Configuration MLflow

L'écart principal vient du fait que **Databricks configure déjà MLflow** dans les notebooks natifs.

| Élément             | En local / éditeur                                                     | Dans un notebook Databricks natif                                                       |
| ------------------- | ---------------------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| `init_mlflow()`     | Charge `settings.yaml`, lit éventuellement `.env`, fixe `tracking_uri` | Détecte `DATABRICKS_RUNTIME_VERSION`, ne charge pas `.env`, ne force pas `tracking_uri` |
| Tracking URI        | `sqlite:///mlflow.db`, URL HTTP ou `databricks`                        | Préconfiguré par Databricks                                                             |
| Experiment path     | Configurable dans `shared/settings.yaml`                               | Typiquement `/Users/<email>/mlflow-demo-sms-spam`                                       |
| Registry model name | `sms-spam-classifier`                                                  | Nom qualifié Unity Catalog, par exemple `probayes.mlops_sms.sms_spam_demo`              |

### Ce que fait désormais `init_mlflow()`

- En local ou depuis un éditeur connecté à Databricks :
  - charge `.env` si présent ;
  - applique `tracking_uri` depuis `shared/settings.yaml` ;
  - prépare l'auth Databricks si le mode est `databricks`.
- Dans un notebook Databricks natif :
  - détecte `DATABRICKS_RUNTIME_VERSION` ;
  - bascule par défaut en mode `databricks` ;
  - n'appelle pas le chargement `.env` ;
  - ne surcharge pas le tracking URI déjà fourni par la plateforme.

### Expériences et modèles

- **Expérience** : utiliser un chemin workspace explicite, idéalement sous `/Users/<email>/...`.
- **Registry** : en Databricks, préférer un nom de modèle **Unity Catalog qualifié**.
- **Aliases** : les usages `@champion` et `@challenger` restent valables, mais ils s'appliquent au modèle UC cible.

> **Note :** la logique métier MLflow ne change pas. Ce sont surtout la résolution de l'expérience et le nom du modèle qui deviennent plus gouvernés.

---

## 4. Adaptations par notebook

| Notebook                          | Adaptation Databricks attendue                                                                                                                                                                                                              |
| --------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `00_setup.ipynb`                  | `init_mlflow()` est plus simple en natif Databricks ; inutile de raisonner en `sqlite:///mlflow.db`. La cellule de vérification sert surtout à montrer qu'un run apparaît bien dans l'expérience Databricks.                                |
| `01_exploration_donnees.ipynb`    | Remplacer le chargement CSV par `load_sms_data(use_spark=True)` ou un DataFrame issu de `spark.table(...)`. Le reste du logging MLflow reste identique.                                                                                     |
| `02_premiers_modeles.ipynb`       | Même adaptation de données. Les blocs `autolog()` et `log_model()` fonctionnent tels quels.                                                                                                                                                 |
| `03_feature_engineering.ipynb`    | Même adaptation de données. Les nested runs et `log_input()` restent valides sans changement conceptuel.                                                                                                                                    |
| `04_tuning_hyperparametres.ipynb` | Même adaptation de données. Optuna + MLflow fonctionne sans changement majeur ; la différence se voit surtout dans l'UI Databricks.                                                                                                         |
| `05_comparaison_selection.ipynb`  | Même adaptation de données ; pour la suite du parcours, viser un `MODEL_NAME` Unity Catalog. La logique de sélection via `search_runs()` reste la même.                                                                                     |
| `06_validation_modele.ipynb`      | Même adaptation que `05`, avec validation d'un modèle enregistré sous un nom UC. Les quality gates restent identiques.                                                                                                                      |
| `07_registry_promotion.ipynb`     | Adapter le nom du modèle vers `catalog.schema.model_name`. Les aliases, tags et promotions restent des APIs MLflow standard.                                                                                                                |
| `08_serving_inference.ipynb`      | En Databricks, conserver surtout le **mode D — Serving Endpoint**. Les modes B (`mlflow models serve`) et C (Docker local) ne sont pas le chemin naturel dans un notebook Databricks.                                                       |
| `09_monitoring_retraining.ipynb`  | Le code custom de drift reste utile pour illustrer le principe, mais en environnement Databricks il faut expliquer que **Lakehouse Monitoring** et les Workflows managés remplacent avantageusement une partie de cette logique artisanale. |

### Lecture pratique pour la démo

- Notebooks `01` à `04` : adaptation principalement sur la **source de données**.
- Notebooks `05` à `07` : adaptation sur la **source de données** et le **nom du modèle Unity Catalog**.
- Notebook `08` : recentrer la démonstration sur le **Serving Endpoint Databricks**.
- Notebook `09` : présenter le code actuel comme un **équivalent pédagogique** avant de faire le pont vers les capacités managées de Databricks.

---

## 5. Databricks Repos et workflow Git

Databricks Repos permet de garder une relation simple entre le dépôt local et le workspace.

### Mise en place

1. Créer ou connecter le repo Git dans **Databricks Repos**.
2. Choisir la branche de travail.
3. Ouvrir les notebooks directement depuis le repo cloné.
4. Attacher un cluster compatible.

### Visibilité des fichiers

Une fois le repo cloné dans Repos, les dossiers importants restent visibles et cohérents :

- `classic-ml/src/` pour le code Python réutilisable
- `shared/` pour la configuration MLflow (init_mlflow, settings)
- `classic-ml/resources/` pour les Databricks Asset Bundles
- `docs/` pour les guides de mode et d'adaptation

### Cycle de travail recommandé

1. Modifier le code en local.
2. Exécuter les validations locales (`pytest`, `python scripts\validate_nbs.py`).
3. Commit puis push dans le dépôt Git.
4. Dans Databricks Repos, faire un **pull** ou synchroniser la branche.
5. Rejouer uniquement le notebook utile à la démo.

> **Recommandation pratique :** pendant la démo, éviter toute édition directement dans Databricks. Le flux le plus lisible reste : **edit local → push → pull dans Repos**.

---

## 6. Ce qui fonctionne sans modification

Plusieurs briques du projet sont déjà alignées avec Databricks et MLflow 3.

| Composant                              | Statut                                      | Pourquoi                                                                                                                |
| -------------------------------------- | ------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| Tracking MLflow pur                    | Fonctionne sans réécriture                  | `log_param`, `log_metric`, `set_tag`, `log_input`, `log_figure`, `log_table`, `log_dict` sont des APIs MLflow standards |
| Registry et aliases                    | Fonctionnent avec adaptation de nommage     | La logique `register_model`, `@champion`, `@challenger` reste la même                                                   |
| Jobs `classic-ml/src/jobs/`            | Déjà compatibles avec une exécution cluster | Ils sont pensés pour être exécutés comme code Python réutilisable, idéalement via wheel                                 |
| Pipelines DABs `classic-ml/resources/` | Déjà dans la bonne direction                | Les Databricks Asset Bundles sont précisément le mécanisme cible pour l'orchestration Databricks                        |
| Logique pédagogique des notebooks      | Globalement conservée                       | La narration MLflow reste valable, seules les entrées/sorties plateforme changent                                       |

> **Conclusion :** la migration vers Databricks n'est pas une réécriture du projet. C'est surtout une adaptation de l'emballage autour d'un noyau MLflow déjà portable.
