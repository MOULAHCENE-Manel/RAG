"""Configuration centralisée (variables d'environnement préfixées RAG_)."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    # Stockage
    db_path: str = "data/rag.db"

    # Authentification / SSO
    auth_mode: Literal["hs256", "oidc"] = "hs256"
    jwt_secret: str = "change-me-in-production"
    jwt_issuer: str | None = None
    jwt_audience: str | None = None
    oidc_jwks_url: str | None = None
    groups_claim: str = "groups"
    roles_claim: str = "roles"

    # Embeddings
    embedding_provider: Literal["hash", "ollama", "gemini", "mistral", "openai", "azure_openai", "sentence_transformers"] = "hash"
    embedding_model: str = "mistral-embed"
    embedding_base_url: str | None = None
    embedding_api_key: str | None = None
    embedding_dim: int = 512  # uniquement pour le fournisseur "hash"

    # LLM
    # Gratuits : ollama (local, aucune clé), groq, gemini et mistral (offres gratuites avec clé)
    llm_provider: Literal["extractive", "ollama", "groq", "gemini", "mistral", "openai", "azure_openai"] = "extractive"
    llm_model: str = "mistral-small-latest"
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    azure_api_version: str = "2024-10-21"
    llm_temperature: float = 0.0
    llm_max_tokens: int = 2000
    # Modèles « à raisonnement » (ex. Gemini 2.5) : "none" / "low"... Vide = valeur du fournisseur.
    llm_reasoning_effort: str | None = None
    http_timeout_s: float = 60.0
    price_input_per_1k: float = 0.0002
    price_output_per_1k: float = 0.0006

    # Découpage
    chunk_size: int = 1000  # caractères
    chunk_overlap: int = 150

    # Recherche
    candidates_k: int = 30
    top_k: int = 5
    rrf_k: int = 60
    bm25_weight: float = 1.0
    vector_weight: float = 1.0
    reranker: Literal["none", "lexical", "cross_encoder"] = "lexical"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_lexical_weight: float = 0.7  # reranker lexical : part lexicale vs similarité vectorielle
    min_relevance: float = 0.2  # en dessous : « je ne sais pas » sans appeler le LLM

    # Garde-fous
    max_query_chars: int = 2000
    block_prompt_injection: bool = True
    strict_citations: bool = True

    # Juge pour l'évaluation RAGAS (par défaut : le LLM principal, ou Ollama en mode extractif)
    judge_provider: Literal["ollama", "groq", "gemini", "mistral", "openai", "azure_openai"] | None = None
    judge_model: str | None = None
    judge_base_url: str | None = None
    judge_api_key: str | None = None

    # Page web de test (/) et émission de jetons de développement, à ne pas activer en production
    dev_ui: bool = False

    # Mode agentique
    agent_max_subqueries: int = 4

    # Observabilité
    store_prompts: bool = False  # les prompts contiennent des extraits de documents protégés
    otel_endpoint: str | None = None  # ex. http://localhost:4318/v1/traces
    otel_headers: str | None = None  # ex. "Authorization=Basic xxx"
    otel_service_name: str = "rag"

    # RGPD
    trace_retention_days: int = 90
    data_region: str = "eu-west-3 (Paris)"


@lru_cache
def get_settings() -> Settings:
    return Settings()
