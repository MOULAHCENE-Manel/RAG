"""Ingestion incrémentale : seuls les documents nouveaux ou modifiés sont ré-encodés.

- contenu inchangé + droits inchangés → rien à faire ;
- contenu inchangé + droits/métadonnées modifiés → mise à jour des ACL seules (immédiate) ;
- contenu modifié → re-découpage, ré-embedding, remplacement atomique ;
- document disparu de la source → suppression (propagation des suppressions, droit à l'effacement).
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field

from ..config import Settings
from ..llm.embeddings import Embedder
from ..models import Chunk, DocumentRecord, SourceDocument
from ..retrieval.index import HybridIndex
from ..security.audit import AuditLog
from ..storage import Store
from .chunking import chunk_pages
from .connectors import Connector

log = logging.getLogger(__name__)


@dataclass
class IngestResult:
    doc_id: str
    status: str  # created | updated | acl_updated | unchanged | skipped | revoked
    chunks: int = 0
    reason: str | None = None


@dataclass
class SyncReport:
    results: list[IngestResult] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for r in self.results:
            out[r.status] = out.get(r.status, 0) + 1
        out["deleted"] = len(self.deleted)
        return out


def content_hash(doc: SourceDocument) -> str:
    h = hashlib.sha256()
    for page, text in doc.pages:
        h.update(f"{page}\x1f{text}\x1e".encode())
    return h.hexdigest()


class Ingestor:
    def __init__(self, settings: Settings, store: Store, index: HybridIndex, embedder: Embedder,
                 audit: AuditLog) -> None:
        self.settings = settings
        self.store = store
        self.index = index
        self.embedder = embedder
        self.audit = audit

    def ingest(self, doc: SourceDocument, actor: str = "system", force: bool = False) -> IngestResult:
        if not doc.allowed_users and not doc.allowed_groups:
            # Refus par défaut : un document sans droits explicites n'est jamais indexé.
            log.warning("Document %s ignoré : aucun droit d'accès défini", doc.id)
            if self.store.get_document(doc.id) is not None:
                # Les droits ont été retirés dans la source : on retire le document de l'index.
                self.delete(doc.id, actor, reason="droits d'accès retirés à la source")
                return IngestResult(doc.id, "revoked", reason="droits d'accès retirés à la source")
            return IngestResult(doc.id, "skipped", reason="aucun droit d'accès défini")
        chash = content_hash(doc)
        record = DocumentRecord(doc.id, doc.source, doc.title, doc.uri, chash,
                                sorted(set(doc.allowed_users)), sorted(set(doc.allowed_groups)), doc.metadata)
        existing = self.store.get_document(doc.id)
        if existing and existing.content_hash == chash and not force:
            same_acl = (existing.allowed_users == record.allowed_users
                        and existing.allowed_groups == record.allowed_groups)
            if same_acl and existing.metadata == record.metadata and existing.title == record.title \
                    and existing.uri == record.uri:
                return IngestResult(doc.id, "unchanged")
            self.store.update_acl_and_metadata(record)
            if existing.title != record.title:
                self._reindex_from_store(doc.id)
            self.audit.log(actor, "document.acl_updated", doc.id, groups=record.allowed_groups,
                           users=record.allowed_users)
            return IngestResult(doc.id, "acl_updated")

        pieces = chunk_pages(doc.pages, self.settings.chunk_size, self.settings.chunk_overlap)
        chunks = [Chunk(f"{doc.id}#{i}", doc.id, i, text, meta) for i, (text, meta) in enumerate(pieces)]
        embeddings = self.embedder.embed_documents([HybridIndex.index_text(doc.title, c.text) for c in chunks])
        with self.index.lock:
            self.store.upsert_document(record, chunks, embeddings)
            self.index.add_document(doc.id, doc.title, chunks, embeddings)
        status = "updated" if existing else "created"
        self.audit.log(actor, f"document.{status}", doc.id, chunks=len(chunks), groups=record.allowed_groups,
                       users=record.allowed_users, content_sha256=chash)
        return IngestResult(doc.id, status, len(chunks))

    def _reindex_from_store(self, doc_id: str) -> None:
        doc = self.store.get_document(doc_id)
        chunks, vectors = self.store.get_document_chunks(doc_id)
        if doc is not None and chunks:
            self.index.add_document(doc_id, doc.title, chunks, vectors)

    def delete(self, doc_id: str, actor: str = "system", reason: str = "") -> bool:
        with self.index.lock:
            deleted = self.store.delete_document(doc_id)
            self.index.remove_document(doc_id)
        if deleted:
            self.audit.log(actor, "document.deleted", doc_id, reason=reason)
        return deleted

    def sync(self, connector: Connector, actor: str = "system", delete_missing: bool = True) -> SyncReport:
        report = SyncReport()
        seen: set[str] = set()
        for doc in connector.iter_documents():
            seen.add(doc.id)
            try:
                report.results.append(self.ingest(doc, actor))
            except Exception as exc:  # un document en échec ne bloque pas la synchronisation
                log.exception("Échec d'ingestion de %s", doc.id)
                report.results.append(IngestResult(doc.id, "skipped", reason=str(exc)))
        if delete_missing:
            for existing in self.store.list_documents(source=connector.source_name):
                if existing.id not in seen:
                    self.delete(existing.id, actor, reason="supprimé de la source")
                    report.deleted.append(existing.id)
        return report
