"""Générateurs de réponses : LLM (Mistral, Azure OpenAI...) ou extractif hors-ligne."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from ..llm.chat import ChatLLM
from ..models import SearchHit
from ..text import split_sentences, tokenize
from .prompts import ABSTAIN_MESSAGE, build_messages


@dataclass
class GenerationResult:
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    messages: list[dict[str, str]] = field(default_factory=list)


class Generator(Protocol):
    def generate(self, question: str, hits: list[SearchHit]) -> GenerationResult: ...


class LLMGenerator:
    def __init__(self, llm: ChatLLM) -> None:
        self.llm = llm

    def generate(self, question: str, hits: list[SearchHit]) -> GenerationResult:
        messages = build_messages(question, hits)
        res = self.llm.chat(messages)
        return GenerationResult(res.text, res.model, res.input_tokens, res.output_tokens, messages)


class ExtractiveGenerator:
    """Réponse composée des phrases les plus pertinentes des sources, chacune citée.

    Aucune hallucination possible (tout est extrait mot pour mot). Sert au mode hors-ligne,
    à la démo et à la CI ; en production, préférer LLMGenerator.
    """

    def __init__(self, max_sentences: int = 3, min_overlap: float = 0.25, relative_cutoff: float = 0.6) -> None:
        self.max_sentences = max_sentences
        self.min_overlap = min_overlap
        self.relative_cutoff = relative_cutoff

    def generate(self, question: str, hits: list[SearchHit]) -> GenerationResult:
        q_terms = set(tokenize(question))
        if not q_terms:
            return GenerationResult(ABSTAIN_MESSAGE, "extractive")
        scored: list[tuple[float, int, int, str]] = []
        for src_idx, h in enumerate(hits, start=1):
            for sent_idx, sent in enumerate(split_sentences(h.text)):
                if sent.lstrip().startswith("#"):
                    continue  # titre Markdown : pas une affirmation
                sent = sent.lstrip("-*• ").strip()
                terms = set(tokenize(sent))
                if len(terms) < 3:
                    continue
                overlap = len(q_terms & terms) / len(q_terms)
                if overlap >= self.min_overlap:
                    # Bonus au rang de la source (le reranker l'a jugée plus pertinente).
                    scored.append((overlap + 0.05 / src_idx, src_idx, sent_idx, sent.strip()))
        if not scored:
            return GenerationResult(ABSTAIN_MESSAGE, "extractive")
        scored.sort(reverse=True)
        top_score = scored[0][0]
        candidates = [x for x in scored if x[0] >= self.relative_cutoff * top_score]
        # Diversité : la meilleure phrase de chaque source d'abord (questions multi-facettes).
        best, used_sources = [], set()
        for item in candidates:
            if item[1] not in used_sources:
                best.append(item)
                used_sources.add(item[1])
        best += [x for x in candidates if x not in best]
        best = best[: self.max_sentences]
        best.sort(key=lambda x: (x[1], x[2]))  # ordre naturel de lecture
        seen: set[str] = set()
        parts = []
        for _, src_idx, _, sent in best:
            if sent in seen:
                continue
            seen.add(sent)
            parts.append(f"{sent.rstrip()} [{src_idx}]")
        return GenerationResult("D'après les documents : " + " ".join(parts), "extractive")
