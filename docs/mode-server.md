# Mode server

Le mode `server` envoie le tracking MLflow vers un serveur partagé.

## 1. Configurer `shared/settings.yaml`

```yaml
mode: server

server:
  tracking_uri: http://localhost:5000
```

Remplacer `http://localhost:5000` par l'URL réelle du serveur si nécessaire.

## 2. Démarrer la stack côté serveur

```cmd
docker compose up -d
```

## 3. Vérifier dans un notebook

Exécuter `init_mlflow()`.
Le message attendu est du type :

```text
MLflow configuré — mode=server, tracking_uri=http://localhost:5000
```

## À retenir

- le notebook ne change pas
- seul le `tracking_uri` change
- l'UI et les runs deviennent partagés entre plusieurs personnes
