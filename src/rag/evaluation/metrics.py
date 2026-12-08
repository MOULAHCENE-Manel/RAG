"""Métriques d'évaluation sans LLM : recherche (recall@k, MRR) et génération (fidélité, pertinence).

Ces métriques sont déterministes et gratuites : elles servent aux tests de non-régression en CI.
L'évaluation fine par LLM juge est assurée par RAGAS (voir ragas_eval.py).
"""

from __future__ import annotations

import re
from typing import Protocol

import numpy as np

from ..llm.embeddings import Embedder
from ..text import split_sentences, tokenize

_CIT = re.compile(r"\[\d+\]")


def recall_at_k(retrieved: list[str], expected: list[str]) -> float:
    if not expected:
        return 1.0
    return len(set(retrieved) & set(expected)) / len(set(expected))


def mrr(retrieved: list[str], expected: list[str]) -> float:
    for i, d in enumerate(retrieved, start=1):
        if d in expected:
            return 1 / i
    return 0.0


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(values, q)) if values else 0.0


class Judge(Protocol):
    def faithfulness(self, answer: str, contexts: list[str]) -> float: ...
    def answer_relevance(self, question: str, answer: str) -> float: ...
    def context_relevance(self, question: str, contexts: list[str]) -> float: ...


class HeuristicJudge:
    def __init__(self, embedder: Embedder, support_threshold: float = 0.6) -> None:
        self.embedder = embedder
        self.support_threshold = support_threshold

    def faithfulness(self, answer: str, contexts: list[str]) -> float:
        """Part des phrases de la réponse dont les termes sont présents dans le contexte."""
        ctx = set(tokenize(" ".join(contexts)))
        sents = [s for s in split_sentences(_CIT.sub("", answer)) if tokenize(s)]
        if not sents:
            return 0.0
        ok = sum(1 for s in sents if len(set(tokenize(s)) & ctx) / len(set(tokenize(s))) >= self.support_threshold)
        return ok / len(sents)

    def answer_relevance(self, question: str, answer: str) -> float:
        q = set(tokenize(question))
        a = set(tokenize(_CIT.sub("", answer)))
        lexical = len(q & a) / len(q) if q else 0.0
        cos = float(self.embedder.embed_query(question) @ self.embedder.embed_query(answer))
        return round(0.5 * lexical + 0.5 * max(0.0, cos), 4)

    def context_relevance(self, question: str, contexts: list[str]) -> float:
        q = set(tokenize(question))
        if not contexts or not q:
            return 0.0
        return sum(1 for c in contexts if len(q & set(tokenize(c))) / len(q) >= 0.3) / len(contexts)
