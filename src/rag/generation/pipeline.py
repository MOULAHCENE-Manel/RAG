"""Orchestration d'une question : garde-fous → recherche → génération → contrôles → traces/audit."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from ..config import Settings
from ..llm.http import ProviderError
from ..models import Principal, SearchHit
from ..observability import Tracer, TraceSink, sha256
from ..retrieval.hybrid import HybridRetriever
from ..security.audit import AuditLog
from ..storage import Store
from .generators import GenerationResult, Generator
from .guardrails import (
    check_query,
    groundedness,
    is_abstention,
    redact_pii,
    sanitize_context,
    validate_citations,
)
from .prompts import ABSTAIN_MESSAGE

log = logging.getLogger(__name__)

AI_NOTICE = "Réponse générée par un système d'IA à partir des documents internes : vérifiez les sources citées."

RetrieveFn = Callable[[Tracer], list[SearchHit]]


@dataclass
class Citation:
    index: int
    doc_id: str
    chunk_id: str
    title: str
    uri: str | None
    page: int | None
    snippet: str


@dataclass
class Answer:
    answer: str
    citations: list[Citation]
    abstained: bool
    trace_id: str
    latency_ms: float
    warnings: list[str] = field(default_factory=list)
    mode: str = "standard"
    cost: float = 0.0
    ai_generated: bool = True
    notice: str = AI_NOTICE
    agent_steps: list[dict[str, Any]] = field(default_factory=list)
    abstain_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RAGPipeline:
    def __init__(self, settings: Settings, store: Store, retriever: HybridRetriever, generator: Generator,
                 audit: AuditLog, sink: TraceSink | None = None) -> None:
        self.settings = settings
        self.store = store
        self.sink = sink or TraceSink(store)
        self.retriever = retriever
        self.generator = generator
        self.audit = audit

    def ask(self, question: str, principal: Principal, filters: dict[str, Any] | None = None,
            top_k: int | None = None) -> Answer:
        def retrieve(tracer: Tracer) -> list[SearchHit]:
            result = self.retriever.retrieve(question, principal, filters, top_k, tracer)
            tracer.set("allowed_documents", result.allowed_documents)
            tracer.set("candidates", result.candidates)
            if result.dropped_by_postcheck:
                self.audit.log(principal.user_id, "security.acl_postcheck_drop", None,
                               dropped=result.dropped_by_postcheck)
            return result.hits

        return self.run(question, principal, retrieve, mode="standard", filters=filters)

    def run(self, question: str, principal: Principal, retrieve: RetrieveFn, mode: str = "standard",
            filters: dict[str, Any] | None = None, agent_steps: list[dict[str, Any]] | None = None) -> Answer:
        s = self.settings
        tracer = Tracer(principal.user_id)
        tracer.set("mode", mode)
        tracer.set("query_redacted", redact_pii(question))
        tracer.set("filters", filters or {})
        warnings: list[str] = []

        # 1. Garde-fous en entrée.
        check = check_query(question, s.max_query_chars, s.block_prompt_injection)
        if not check.allowed:
            tracer.set("abstain_reason", "blocked_query")
            self.audit.log(principal.user_id, "query.blocked", None, reasons=check.reasons,
                           query_sha256=sha256(question))
            return self._finish(tracer, principal, "Requête refusée : " + "; ".join(check.reasons), [], True,
                                check.reasons, mode, agent_steps)

        # 2. Recherche (ACL appliquées avant la recherche).
        hits = retrieve(tracer)
        hits, flagged = sanitize_context(hits)
        if flagged:
            warnings.append(f"{len(flagged)} extrait(s) écarté(s) : instructions suspectes dans un document")
            self.audit.log(principal.user_id, "security.context_injection", None, chunks=flagged)
        tracer.set("retrieved", [
            {"chunk_id": h.chunk_id, "doc_id": h.doc_id, "score": round(h.score, 4), "scores": h.scores}
            for h in hits
        ])

        # 3. Abstention sans appel LLM si le contexte est insuffisant.
        if not hits or hits[0].score < s.min_relevance:
            tracer.set("abstain_reason", "no_context" if not hits else "low_relevance")
            return self._finish(tracer, principal, ABSTAIN_MESSAGE, [], True, warnings, mode, agent_steps)

        # 4. Génération.
        with tracer.span("generation"):
            try:
                gen = self.generator.generate(question, hits)
            except Exception as exc:  # panne fournisseur : échec propre, tracé
                log.exception("Erreur de génération")
                tracer.set("error", type(exc).__name__)
                tracer.set("abstain_reason", "llm_error")
                detail = str(exc)[:400] if isinstance(exc, ProviderError | RuntimeError) else type(exc).__name__
                return self._finish(tracer, principal, "Le service de génération est indisponible, réessayez.",
                                    [], True, [f"erreur du fournisseur LLM ({s.llm_provider} / {s.llm_model}) : "
                                               f"{detail}"], mode, agent_steps)
        self._record_generation(tracer, gen)

        # 5. Contrôles en sortie : citations valides, ancrage, abstention.
        text, cited, invalid = validate_citations(gen.text, len(hits))
        if invalid:
            warnings.append(f"citations invalides supprimées : {invalid}")
        if is_abstention(text):
            tracer.set("abstain_reason", "model_abstained")
            return self._finish(tracer, principal, ABSTAIN_MESSAGE, [], True, warnings, mode, agent_steps)
        if not cited and s.strict_citations:
            warnings.append("réponse sans citation rejetée (mode strict)")
            tracer.set("abstain_reason", "uncited_answer")
            return self._finish(tracer, principal, ABSTAIN_MESSAGE, [], True, warnings, mode, agent_steps)
        ground = groundedness(text, [hits[i - 1].text for i in cited] or [h.text for h in hits])
        tracer.set("groundedness", round(ground, 3))
        if ground < 0.5:
            warnings.append("ancrage faible : vérifiez attentivement les sources")

        citations = [
            Citation(i, hits[i - 1].doc_id, hits[i - 1].chunk_id, hits[i - 1].title, hits[i - 1].uri,
                     hits[i - 1].metadata.get("page"), hits[i - 1].text[:300])
            for i in cited
        ]
        return self._finish(tracer, principal, text, citations, False, warnings, mode, agent_steps)

    def _record_generation(self, tracer: Tracer, gen: GenerationResult) -> None:
        s = self.settings
        cost = gen.input_tokens / 1000 * s.price_input_per_1k + gen.output_tokens / 1000 * s.price_output_per_1k
        tracer.set("model", gen.model)
        tracer.set("tokens", {"input": gen.input_tokens, "output": gen.output_tokens})
        tracer.set("cost", round(cost, 6))
        prompt_text = "\n".join(m["content"] for m in gen.messages)
        if s.store_prompts:
            tracer.set("prompt", gen.messages)
        elif prompt_text:
            tracer.set("prompt_sha256", sha256(prompt_text))

    def _finish(self, tracer: Tracer, principal: Principal, text: str, citations: list[Citation],
                abstained: bool, warnings: list[str], mode: str,
                agent_steps: list[dict[str, Any]] | None) -> Answer:
        tracer.set("abstained", abstained)
        tracer.set("cited_doc_ids", sorted({c.doc_id for c in citations}))
        tracer.set("warnings", warnings)
        if self.settings.store_prompts:
            tracer.set("answer", text)
        else:
            tracer.set("answer_sha256", sha256(text))
        if agent_steps:
            tracer.set("agent_steps", agent_steps)
        record = tracer.finish()
        self.sink.emit(record)
        # Qui a vu quoi : identifiants des documents restitués, sans leur contenu.
        self.audit.log(principal.user_id, "query", None, trace_id=tracer.id, mode=mode, abstained=abstained,
                       documents=record["cited_doc_ids"])
        return Answer(text, citations, abstained, tracer.id, record["latency_ms"], warnings, mode,
                      record.get("cost", 0.0), agent_steps=agent_steps or [],
                      abstain_reason=record.get("abstain_reason") if abstained else None)
