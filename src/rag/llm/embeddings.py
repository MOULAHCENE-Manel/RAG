"""Fournisseurs d'embeddings interchangeables."""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from typing import Protocol

import httpx
import numpy as np

from ..config import Settings
from ..text import normalize, tokenize
from .http import auth_headers, post_json, provider_endpoint


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


def _l2(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype(np.float32)


class HashEmbedder:
    """Embedding déterministe hors-ligne (hachage de mots, bigrammes et trigrammes de caractères).

    Pour la démo, la CI et les environnements isolés. Ce n'est pas un modèle sémantique :
    en production, utiliser mistral-embed, un modèle Azure OpenAI ou un modèle local (bge-m3...).
    """

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def _features(self, text: str) -> list[tuple[str, float]]:
        toks = tokenize(text)
        feats = [(f"w:{t}", 1.0) for t in toks]
        feats += [(f"b:{a}_{b}", 0.5) for a, b in zip(toks, toks[1:], strict=False)]
        for t in toks:
            padded = f"#{t}#"
            feats += [(f"c:{padded[i:i + 3]}", 0.2) for i in range(len(padded) - 2)]
        return feats

    def _embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for feat, weight in self._features(normalize(text)):
            h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "little")
            vec[h % self.dim] += weight if (h >> 63) & 1 else -weight
        return vec

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _l2(np.stack([self._embed(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


class OpenAICompatibleEmbedder:
    """Mistral (mistral-embed), Azure OpenAI, OpenAI ou tout serveur compatible (vLLM, TEI, Ollama...)."""

    def __init__(self, provider: str, model: str, base_url: str | None, api_key: str | None,
                 api_version: str = "2024-10-21", timeout_s: float = 60.0, batch_size: int = 32) -> None:
        self.model = model
        self.batch_size = batch_size
        self.url, headers, azure = provider_endpoint(provider, base_url, model, "embeddings", api_version)
        self.headers = headers | auth_headers(api_key, azure)
        self.client = httpx.Client(timeout=timeout_s)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            data = post_json(self.client, self.url, {"model": self.model, "input": batch}, self.headers)
            items = sorted(data["data"], key=lambda d: d.get("index", 0))
            vectors.extend(item["embedding"] for item in items)
        return _l2(np.asarray(vectors, dtype=np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


class SentenceTransformerEmbedder:
    """Modèle local (aucune donnée ne sort de l'infrastructure). Ex. BAAI/bge-m3."""

    def __init__(self, model: str) -> None:
        from sentence_transformers import SentenceTransformer  # dépendance optionnelle

        self.model = SentenceTransformer(model)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _l2(np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


class CachedEmbedder:
    """Cache LRU des embeddings de requêtes (latence et coût réduits sur les questions fréquentes)."""

    def __init__(self, inner: Embedder, max_size: int = 2048) -> None:
        self.inner = inner
        self.max_size = max_size
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self.inner.embed_documents(texts)

    def embed_query(self, text: str) -> np.ndarray:
        if text in self._cache:
            self._cache.move_to_end(text)
            return self._cache[text]
        vec = self.inner.embed_query(text)
        self._cache[text] = vec
        if len(self._cache) > self.max_size:
            self._cache.popitem(last=False)
        return vec


def build_embedder(settings: Settings) -> Embedder:
    p = settings.embedding_provider
    if p == "hash":
        inner: Embedder = HashEmbedder(settings.embedding_dim)
    elif p == "sentence_transformers":
        inner = SentenceTransformerEmbedder(settings.embedding_model)
    else:
        inner = OpenAICompatibleEmbedder(
            p, settings.embedding_model,
            settings.embedding_base_url or (settings.llm_base_url if p == settings.llm_provider else None),
            # La clé du LLM n'est réutilisée que pour le même fournisseur (jamais une clé Groq envoyée à Google).
            settings.embedding_api_key or (settings.llm_api_key if p == settings.llm_provider else None),
            settings.azure_api_version, settings.http_timeout_s,
        )
    return CachedEmbedder(inner)
