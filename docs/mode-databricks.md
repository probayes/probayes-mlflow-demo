# Mode Databricks

Le mode `databricks` envoie le tracking MLflow vers le workspace Databricks.

→ [Guide détaillé des adaptations Databricks](databricks-adaptation.md)

## 1. Configurer `shared/settings.yaml`

```yaml
mode: databricks

databricks:
  tracking_uri: databricks
```

Cette configuration reste utile quand on lance les notebooks depuis un éditeur local ou quand on pointe vers Databricks depuis l'extérieur.

## 2. Renseigner `.env` pour un usage depuis l'extérieur de Databricks

Créer un fichier `mlflow-demo/.env` :

```dotenv
DATABRICKS_HOST=https://adb-xxxxxxxxxxxxxxxx.x.azuredatabricks.net
DATABRICKS_TOKEN=dapi...
DATABRICKS_EXPERIMENT_PATH=/Users/votre.email@probayes.com/mlflow-demo-sms-spam
```

Le projet charge automatiquement ce fichier dans `init_mlflow()`.

## 3. Cas particulier : notebook Databricks natif

Dans un notebook exécuté directement dans Databricks :

- `init_mlflow()` détecte `DATABRICKS_RUNTIME_VERSION` ;
- le chargement de `.env` est ignoré ;
- le `tracking_uri` n'est pas forcé, car Databricks fournit déjà la configuration MLflow.

Autrement dit, dans ce contexte, l'appel reste simplement :

```python
from shared.mlflow_setup import init_mlflow

init_mlflow()
```

## 4. Vérifier dans un notebook

Exécuter `init_mlflow()`.
Le message attendu est du type :

```text
MLflow configuré — mode=databricks, tracking_uri=databricks
```

Dans un notebook Databricks natif, la valeur exacte du tracking URI affiché peut dépendre du runtime, mais le mode doit rester `databricks`.

## À retenir

- `shared/settings.yaml` choisit le mode
- `.env` contient `DATABRICKS_HOST` et `DATABRICKS_TOKEN` quand on travaille hors Databricks
- dans un notebook Databricks natif, `init_mlflow()` réutilise la configuration MLflow fournie par la plateforme
- pour les adaptations notebook par notebook, utiliser `docs/databricks-adaptation.md`
- les notebooks 08 et 09 demandent en plus un environnement Databricks opérationnel pour serving et monitoring
