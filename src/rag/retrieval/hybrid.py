"""Recherche hybride : pré-filtrage ACL/métadonnées → BM25 + vecteurs → fusion RRF → reranking."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from ..config import Settings
from ..llm.embeddings import Embedder
from ..models import Principal, SearchHit
from ..observability import Tracer
from ..storage import Store
from .index import HybridIndex
from .rerank import CrossEncoderReranker, LexicalReranker, NoReranker, Reranker

log = logging.getLogger(__name__)


def reciprocal_rank_fusion(rankings: list[list[tuple[str, float]]], weights: list[float],
                           k: int = 60) -> list[tuple[str, float]]:
    fused: dict[str, float] = {}
    for ranking, w in zip(rankings, weights, strict=True):
        for rank, (cid, _) in enumerate(ranking):
            fused[cid] = fused.get(cid, 0.0) + w / (k + rank + 1)
    return sorted(fused.items(), key=lambda kv: kv[1], reverse=True)


@dataclass
class RetrievalResult:
    hits: list[SearchHit]
    allowed_documents: int
    candidates: int
    dropped_by_postcheck: int = 0
    debug: dict[str, Any] = field(default_factory=dict)


def build_reranker(settings: Settings, index: HybridIndex) -> Reranker:
    if settings.reranker == "cross_encoder":
        return CrossEncoderReranker(settings.reranker_model)
    if settings.reranker == "lexical":
        return LexicalReranker(index.bm25, settings.rerank_lexical_weight)
    return NoReranker()


class HybridRetriever:
    def __init__(self, settings: Settings, store: Store, index: HybridIndex, embedder: Embedder,
                 reranker: Reranker) -> None:
        self.settings = settings
        self.store = store
        self.index = index
        self.embedder = embedder
        self.reranker = reranker

    def retrieve(self, query: str, principal: Principal, filters: dict[str, Any] | None = None,
                 top_k: int | None = None, tracer: Tracer | None = None) -> RetrievalResult:
        s = self.settings
        top_k = top_k or s.top_k
        tracer = tracer or Tracer.noop()

        # 1. Pré-filtrage : droits hérités de la source + filtres de métadonnées.
        with tracer.span("acl_prefilter"):
            allowed_docs = self.store.allowed_doc_ids(principal, filters)
            allowed_chunks = self.index.chunk_ids_for_docs(allowed_docs)
        if not allowed_chunks:
            return RetrievalResult([], len(allowed_docs), 0)

        # 2. Recherche lexicale + sémantique restreinte aux chunks autorisés.
        with tracer.span("bm25"):
            bm25 = self.index.bm25.search(query, allowed_chunks, s.candidates_k)
        with tracer.span("vector"):
            qvec = self.embedder.embed_query(query)
            vec = self.index.vectors.search(qvec, allowed_chunks, s.candidates_k)

        # 3. Fusion des rangs (Reciprocal Rank Fusion).
        fused = reciprocal_rank_fusion([bm25, vec], [s.bm25_weight, s.vector_weight], s.rrf_k)
        fused = fused[: s.candidates_k]
        bm25_scores, vec_scores = dict(bm25), dict(vec)

        records = self.store.get_chunks([cid for cid, _ in fused])
        hits: list[SearchHit] = []
        for cid, rrf in fused:
            if cid not in records:
                continue
            chunk, doc = records[cid]
            vscore = vec_scores.get(cid)
            if vscore is None:  # similarité manquante (hors top vecteurs) : calcul direct
                pos = self.index.vectors.pos.get(cid)
                vscore = float(self.index.vectors.vectors[pos] @ qvec) if pos is not None else 0.0
            hits.append(SearchHit(
                chunk_id=cid, doc_id=chunk.doc_id, text=chunk.text, title=doc.title, uri=doc.uri,
                metadata={**doc.metadata, **chunk.metadata},
                score=rrf,
                scores={"rrf": round(rrf, 5), "bm25": round(bm25_scores.get(cid, 0.0), 4),
                        "vector": round(vscore, 4)},
            ))

        # 4. Reranking.
        with tracer.span("rerank"):
            hits = self.reranker.rerank(query, hits)[:top_k]

        # 5. Défense en profondeur : re-vérification des droits sur le résultat final.
        safe = [h for h in hits if h.doc_id in allowed_docs]
        dropped = len(hits) - len(safe)
        if dropped:
            log.error("SECURITE : %d résultat(s) hors droits écarté(s) pour %s", dropped, principal.user_id)
        return RetrievalResult(safe, len(allowed_docs), len(fused), dropped)
