# genai-rag — À venir

Cette section contiendra la démo **GenAI / RAG avec MLflow** : tracing LLM, évaluation LLM-as-judge, registry et monitoring de qualité d'un pipeline RAG.

Fonctionnalités couvertes :

- Tracing multi-span avec `@mlflow.trace` (spans CHAIN, RETRIEVER, LLM)
- Évaluation avec `mlflow.genai.evaluate` + scorers (RetrievalGroundedness, RelevanceToQuery)
- Registry et aliases champion/challenger pour un modèle RAG `pyfunc`
- Monitoring de dérive qualité en time series

> Work in progress — disponible prochainement.
