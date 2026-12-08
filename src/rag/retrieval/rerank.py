"""Reranking : réordonne les candidats et produit un score de pertinence dans [0, 1]."""

from __future__ import annotations

import math
from typing import Protocol

from ..models import SearchHit
from ..text import tokenize
from .index import BM25Index


class Reranker(Protocol):
    def rerank(self, query: str, hits: list[SearchHit]) -> list[SearchHit]: ...


class NoReranker:
    """Conserve l'ordre de fusion ; score = similarité vectorielle bornée."""

    def rerank(self, query: str, hits: list[SearchHit]) -> list[SearchHit]:
        for h in hits:
            h.score = max(0.0, min(1.0, h.scores.get("vector", 0.0)))
            h.scores["rerank"] = h.score
        return hits


class LexicalReranker:
    """Reranker léger sans modèle : couverture des termes de la requête pondérée par l'IDF,
    combinée à la similarité vectorielle. Une question portant sur un terme absent des documents
    obtient un score faible, ce qui déclenche le « je ne sais pas »."""

    def __init__(self, bm25: BM25Index, lexical_weight: float = 0.7) -> None:
        self.bm25 = bm25
        self.lexical_weight = lexical_weight

    def rerank(self, query: str, hits: list[SearchHit]) -> list[SearchHit]:
        q_terms = set(tokenize(query))
        weights = {t: self.bm25.idf(t) for t in q_terms}
        total = sum(weights.values())
        for h in hits:
            terms = set(tokenize(f"{h.title}\n{h.text}"))
            coverage = sum(w for t, w in weights.items() if t in terms) / total if total else 0.0
            vec = max(0.0, h.scores.get("vector", 0.0))
            h.score = self.lexical_weight * coverage + (1 - self.lexical_weight) * vec
            h.scores["rerank"] = round(h.score, 4)
        return sorted(hits, key=lambda h: h.score, reverse=True)


class CrossEncoderReranker:
    """Cross-encoder local (ex. BAAI/bge-reranker-v2-m3, multilingue, exécutable on-premise)."""

    def __init__(self, model: str) -> None:
        from sentence_transformers import CrossEncoder  # dépendance optionnelle

        self.model = CrossEncoder(model)

    def rerank(self, query: str, hits: list[SearchHit]) -> list[SearchHit]:
        if not hits:
            return hits
        raw = self.model.predict([(query, f"{h.title}\n{h.text}") for h in hits])
        for h, s in zip(hits, raw, strict=True):
            s = float(s)
            h.score = s if 0.0 <= s <= 1.0 else 1 / (1 + math.exp(-s))
            h.scores["rerank"] = round(h.score, 4)
        return sorted(hits, key=lambda h: h.score, reverse=True)
