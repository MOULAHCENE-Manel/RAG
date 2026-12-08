"""Assemblage des composants (injection de dépendances simple)."""

from __future__ import annotations

from dataclasses import dataclass

from .agent import AgenticRAG
from .config import Settings, get_settings
from .generation.generators import ExtractiveGenerator, Generator, LLMGenerator
from .generation.pipeline import RAGPipeline
from .ingestion.pipeline import Ingestor
from .llm.chat import ChatLLM, build_chat_llm
from .llm.embeddings import Embedder, build_embedder
from .observability import build_sink
from .retrieval.hybrid import HybridRetriever, build_reranker
from .retrieval.index import HybridIndex
from .security.audit import AuditLog
from .storage import Store


@dataclass
class Components:
    settings: Settings
    store: Store
    index: HybridIndex
    embedder: Embedder
    retriever: HybridRetriever
    llm: ChatLLM | None
    generator: Generator
    pipeline: RAGPipeline
    agent: AgenticRAG
    ingestor: Ingestor
    audit: AuditLog


def build_components(settings: Settings | None = None) -> Components:
    settings = settings or get_settings()
    store = Store(settings.db_path)
    index = HybridIndex()
    index.load_from_store(store)
    embedder = build_embedder(settings)
    audit = AuditLog(store)
    retriever = HybridRetriever(settings, store, index, embedder, build_reranker(settings, index))
    llm = build_chat_llm(settings)
    generator: Generator = LLMGenerator(llm) if llm is not None else ExtractiveGenerator()
    pipeline = RAGPipeline(settings, store, retriever, generator, audit, build_sink(settings, store))
    agent = AgenticRAG(pipeline, retriever, llm, settings.agent_max_subqueries)
    ingestor = Ingestor(settings, store, index, embedder, audit)
    return Components(settings, store, index, embedder, retriever, llm, generator, pipeline, agent,
                      ingestor, audit)
