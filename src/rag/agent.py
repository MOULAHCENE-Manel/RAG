"""RAG agentique : décomposition de la question, recherches multiples, reformulation, synthèse.

Chaque sous-recherche passe par le même retriever, donc par le même filtrage ACL : le mode
agentique n'élargit jamais le périmètre documentaire de l'utilisateur.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .generation.pipeline import Answer, RAGPipeline
from .llm.chat import ChatLLM
from .models import Principal, SearchHit
from .observability import Tracer
from .retrieval.hybrid import HybridRetriever
from .text import tokenize

PLANNER_PROMPT = """Décompose la question de l'utilisateur en sous-questions de recherche documentaire
autonomes (au plus {n}). Si la question est simple, renvoie-la telle quelle.
Réponds uniquement en JSON : {{"sous_questions": ["...", "..."]}}"""

REFORMULATE_PROMPT = """La recherche documentaire n'a rien donné pour la question ci-dessous.
Propose une reformulation avec des mots-clés et synonymes susceptibles de figurer dans des documents
internes d'entreprise. Réponds uniquement par la reformulation."""

_SPLIT_RE = re.compile(r"\?\s+|;\s*|\s+(?:et aussi|ainsi que|et puis|puis|and also)\s+|\s+et\s+(?=(?:quel|quelle|quels|quelles|comment|combien|pourquoi|qui|quand|o[uù])\b)", re.I)


class AgenticRAG:
    def __init__(self, pipeline: RAGPipeline, retriever: HybridRetriever, llm: ChatLLM | None,
                 max_subqueries: int = 4) -> None:
        self.pipeline = pipeline
        self.retriever = retriever
        self.llm = llm
        self.max_subqueries = max_subqueries

    def plan(self, question: str) -> list[str]:
        if self.llm is not None:
            try:
                res = self.llm.chat([
                    {"role": "system", "content": PLANNER_PROMPT.format(n=self.max_subqueries)},
                    {"role": "user", "content": question},
                ], temperature=0.0)
                match = re.search(r"\{.*\}", res.text, re.S)
                subs = json.loads(match.group(0))["sous_questions"] if match else []
                subs = [s.strip() for s in subs if isinstance(s, str) and s.strip()]
                if subs:
                    return subs[: self.max_subqueries]
            except Exception:  # repli heuristique si le planificateur échoue
                pass
        parts = [p.strip(" ?") for p in _SPLIT_RE.split(question) if p and len(tokenize(p)) >= 2]
        return (parts or [question])[: self.max_subqueries]

    def reformulate(self, question: str) -> str:
        if self.llm is not None:
            try:
                return self.llm.chat([
                    {"role": "system", "content": REFORMULATE_PROMPT},
                    {"role": "user", "content": question},
                ], temperature=0.2).text.strip()
            except Exception:
                pass
        return " ".join(tokenize(question))  # repli : mots-clés seuls

    def ask(self, question: str, principal: Principal, filters: dict[str, Any] | None = None,
            top_k: int | None = None) -> Answer:
        steps: list[dict[str, Any]] = []
        min_rel = self.pipeline.settings.min_relevance
        per_query_k = top_k or self.pipeline.settings.top_k

        def retrieve(tracer: Tracer) -> list[SearchHit]:
            with tracer.span("agent_plan"):
                subqueries = self.plan(question)
            steps.append({"step": "plan", "sub_questions": subqueries})
            merged: dict[str, SearchHit] = {}
            best_per_query: list[list[SearchHit]] = []
            for sq in subqueries:
                with tracer.span("agent_search", sub_question=sq):
                    hits = self.retriever.retrieve(sq, principal, filters, per_query_k, tracer).hits
                if not hits or hits[0].score < min_rel:
                    alt = self.reformulate(sq)
                    steps.append({"step": "reformulate", "from": sq, "to": alt})
                    if alt and alt != sq:
                        hits = self.retriever.retrieve(alt, principal, filters, per_query_k, tracer).hits
                steps.append({"step": "search", "query": sq, "results": [h.doc_id for h in hits],
                              "top_score": round(hits[0].score, 3) if hits else None})
                relevant = [h for h in hits if h.score >= min_rel]
                best_per_query.append(relevant)
                for h in relevant:
                    if h.chunk_id not in merged or merged[h.chunk_id].score < h.score:
                        merged[h.chunk_id] = h
            # Entrelacement : les meilleurs résultats de chaque sous-question d'abord.
            ordered: list[SearchHit] = []
            seen: set[str] = set()
            for rank in range(per_query_k):
                for hits in best_per_query:
                    if rank < len(hits) and hits[rank].chunk_id not in seen:
                        seen.add(hits[rank].chunk_id)
                        ordered.append(merged[hits[rank].chunk_id])
            limit = min(8, per_query_k * max(1, len(subqueries)))
            return ordered[:limit]

        return self.pipeline.run(question, principal, retrieve, mode="agentic", filters=filters,
                                 agent_steps=steps)
