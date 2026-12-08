"""Traçage des requêtes et export OpenTelemetry.

Chaque question produit une trace : étapes chronométrées (spans), extraits récupérés avec leurs
scores, modèle, tokens, coût et, le cas échéant, raison de l'abstention. Les traces sont stockées
en base et peuvent être exportées au format OpenTelemetry (Jaeger, Grafana Tempo, Langfuse,
Arize Phoenix...).

Le texte des documents et des réponses n'est pas conservé par défaut (seulement des empreintes
SHA-256) : la lecture des traces ne doit pas donner accès à des contenus hors des droits du lecteur.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .config import Settings
    from .storage import Store

log = logging.getLogger("rag.trace")


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class Tracer:
    """Collecte les informations d'une requête. Les spans sont datés relativement au début."""

    def __init__(self, user_id: str | None = None, enabled: bool = True) -> None:
        self.id = uuid.uuid4().hex
        self.enabled = enabled
        self.user_id = user_id
        self.ts = time.time()
        self._t0 = time.perf_counter()
        self.spans: list[dict[str, Any]] = []
        self.data: dict[str, Any] = {}

    @classmethod
    def noop(cls) -> Tracer:
        return cls(enabled=False)

    @contextmanager
    def span(self, name: str, **attrs: Any):
        start = time.perf_counter()
        try:
            yield
        finally:
            if self.enabled:
                self.spans.append({
                    "name": name,
                    "start_ms": round((start - self._t0) * 1000, 2),
                    "ms": round((time.perf_counter() - start) * 1000, 2),
                    **attrs,
                })

    def set(self, key: str, value: Any) -> None:
        self.data[key] = value

    @property
    def elapsed_ms(self) -> float:
        return round((time.perf_counter() - self._t0) * 1000, 2)

    def finish(self) -> dict[str, Any]:
        record = {"id": self.id, "ts": self.ts, "user_id": self.user_id, "latency_ms": self.elapsed_ms,
                  "spans": self.spans, **self.data}
        record.setdefault("cost", 0.0)
        return record


class OTelExporter:
    """Convertit une trace en spans OpenTelemetry (conventions `gen_ai.*` pour le modèle).

    L'identifiant utilisateur est pseudonymisé (empreinte) avant de quitter l'application.
    """

    def __init__(self, service_name: str, endpoint: str | None = None, headers: dict[str, str] | None = None,
                 span_exporter: Any = None) -> None:
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor

        if span_exporter is None:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

            processor: Any = BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint, headers=headers))
        else:
            processor = SimpleSpanProcessor(span_exporter)
        self.provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
        self.provider.add_span_processor(processor)
        self.tracer = self.provider.get_tracer("rag")

    @staticmethod
    def _attributes(record: dict[str, Any]) -> dict[str, Any]:
        tokens = record.get("tokens") or {}
        attrs = {
            "rag.trace_id": record["id"],
            "enduser.id": sha256(record.get("user_id") or "")[:16],
            "rag.mode": record.get("mode"),
            "rag.abstained": record.get("abstained"),
            "rag.abstain_reason": record.get("abstain_reason"),
            "rag.retrieved_count": len(record.get("retrieved", [])),
            "rag.groundedness": record.get("groundedness"),
            "rag.cost": record.get("cost"),
            "gen_ai.request.model": record.get("model"),
            "gen_ai.usage.input_tokens": tokens.get("input"),
            "gen_ai.usage.output_tokens": tokens.get("output"),
        }
        return {k: v for k, v in attrs.items() if v is not None}

    def export(self, record: dict[str, Any]) -> None:
        from opentelemetry import trace

        start = int(record["ts"] * 1e9)
        root = self.tracer.start_span("rag.query", start_time=start, attributes=self._attributes(record))
        context = trace.set_span_in_context(root)
        for span in record.get("spans", []):
            span_start = start + int(span.get("start_ms", 0) * 1e6)
            attrs = {f"rag.{k}": v for k, v in span.items()
                     if k not in ("name", "start_ms", "ms") and isinstance(v, str | int | float | bool)}
            child = self.tracer.start_span(f"rag.{span['name']}", context=context, start_time=span_start,
                                           attributes=attrs)
            child.end(end_time=span_start + int(span["ms"] * 1e6))
        root.end(end_time=start + int(record["latency_ms"] * 1e6))

    def shutdown(self) -> None:
        self.provider.shutdown()


class TraceSink:
    """Destination des traces : base de données, journal JSON et, en option, OpenTelemetry."""

    def __init__(self, store: Store, otel: OTelExporter | None = None) -> None:
        self.store = store
        self.otel = otel

    def emit(self, record: dict[str, Any]) -> None:
        self.store.save_trace(record)
        log.info(json.dumps({"event": "rag_query", "trace_id": record["id"], "latency_ms": record["latency_ms"],
                             "abstained": record.get("abstained"), "cost": record.get("cost")}))
        if self.otel is not None:
            try:
                self.otel.export(record)
            except Exception:
                log.exception("Échec de l'export OpenTelemetry")


def parse_headers(raw: str | None) -> dict[str, str]:
    """`"Authorization=Basic abc,X-Org=1"` -> dictionnaire d'en-têtes."""
    headers = {}
    for part in (raw or "").split(","):
        if "=" in part:
            key, value = part.split("=", 1)
            headers[key.strip()] = value.strip()
    return headers


def build_sink(settings: Settings, store: Store) -> TraceSink:
    otel = None
    if settings.otel_endpoint:
        try:
            otel = OTelExporter(settings.otel_service_name, settings.otel_endpoint,
                                parse_headers(settings.otel_headers))
        except ImportError:
            log.warning("RAG_OTEL_ENDPOINT est défini mais OpenTelemetry n'est pas installé : "
                        'pip install -e ".[otel]"')
    return TraceSink(store, otel)
