"""Persistance SQLite : documents, ACL, chunks, traces, retours utilisateurs, journal d'audit.

SQLite suffit pour un déploiement mono-instance. Pour monter en charge, remplacer cette classe
par une implémentation PostgreSQL (+ pgvector) qui respecte la même interface.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from .models import Chunk, DocumentRecord, Principal

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    title TEXT,
    uri TEXT,
    content_hash TEXT NOT NULL,
    metadata TEXT NOT NULL DEFAULT '{}',
    created_at REAL,
    updated_at REAL
);
CREATE INDEX IF NOT EXISTS idx_documents_source ON documents(source);

CREATE TABLE IF NOT EXISTS document_acl (
    doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    principal_type TEXT NOT NULL CHECK (principal_type IN ('user', 'group')),
    principal TEXT NOT NULL,
    PRIMARY KEY (doc_id, principal_type, principal)
);
CREATE INDEX IF NOT EXISTS idx_acl_principal ON document_acl(principal_type, principal);

CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    text TEXT NOT NULL,
    metadata TEXT NOT NULL DEFAULT '{}',
    embedding BLOB
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);

CREATE TABLE IF NOT EXISTS traces (
    id TEXT PRIMARY KEY,
    ts REAL NOT NULL,
    user_id TEXT,
    payload TEXT NOT NULL,
    latency_ms REAL,
    cost REAL
);
CREATE INDEX IF NOT EXISTS idx_traces_user ON traces(user_id);
CREATE INDEX IF NOT EXISTS idx_traces_ts ON traces(ts);

CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trace_id TEXT NOT NULL,
    user_id TEXT,
    rating INTEGER NOT NULL CHECK (rating IN (-1, 1)),
    comment TEXT,
    ts REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_feedback_user ON feedback(user_id);

CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    resource TEXT,
    details TEXT NOT NULL DEFAULT '{}',
    prev_hash TEXT NOT NULL,
    hash TEXT NOT NULL
);
"""

_META_KEY_RE = re.compile(r"^[A-Za-z0-9_]+$")


class Store:
    def __init__(self, path: str = ":memory:") -> None:
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._lock:
            if path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(SCHEMA)

    # Documents
    def get_document(self, doc_id: str) -> DocumentRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
            if row is None:
                return None
            return self._row_to_doc(row)

    def _row_to_doc(self, row: sqlite3.Row) -> DocumentRecord:
        acl = self._conn.execute(
            "SELECT principal_type, principal FROM document_acl WHERE doc_id = ?", (row["id"],)
        ).fetchall()
        return DocumentRecord(
            id=row["id"],
            source=row["source"],
            title=row["title"] or "",
            uri=row["uri"],
            content_hash=row["content_hash"],
            allowed_users=sorted(a["principal"] for a in acl if a["principal_type"] == "user"),
            allowed_groups=sorted(a["principal"] for a in acl if a["principal_type"] == "group"),
            metadata=json.loads(row["metadata"]),
            created_at=row["created_at"] or 0.0,
            updated_at=row["updated_at"] or 0.0,
        )

    def list_documents(self, source: str | None = None) -> list[DocumentRecord]:
        with self._lock:
            if source is None:
                rows = self._conn.execute("SELECT * FROM documents ORDER BY id").fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM documents WHERE source = ? ORDER BY id", (source,)
                ).fetchall()
            return [self._row_to_doc(r) for r in rows]

    def upsert_document(self, doc: DocumentRecord, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        """Remplace atomiquement un document, ses droits et ses chunks."""
        now = time.time()
        with self._lock, self._conn:
            existing = self._conn.execute("SELECT created_at FROM documents WHERE id = ?", (doc.id,)).fetchone()
            created = existing["created_at"] if existing else now
            self._conn.execute("DELETE FROM documents WHERE id = ?", (doc.id,))
            self._conn.execute(
                "INSERT INTO documents (id, source, title, uri, content_hash, metadata, created_at, updated_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (doc.id, doc.source, doc.title, doc.uri, doc.content_hash,
                 json.dumps(doc.metadata, ensure_ascii=False), created, now),
            )
            self._write_acl(doc)
            self._conn.executemany(
                "INSERT INTO chunks (id, doc_id, position, text, metadata, embedding) VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (c.id, c.doc_id, c.position, c.text, json.dumps(c.metadata, ensure_ascii=False),
                     np.asarray(embeddings[i], dtype=np.float32).tobytes())
                    for i, c in enumerate(chunks)
                ],
            )

    def update_acl_and_metadata(self, doc: DocumentRecord) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE documents SET title = ?, uri = ?, metadata = ?, updated_at = ? WHERE id = ?",
                (doc.title, doc.uri, json.dumps(doc.metadata, ensure_ascii=False), time.time(), doc.id),
            )
            self._conn.execute("DELETE FROM document_acl WHERE doc_id = ?", (doc.id,))
            self._write_acl(doc)

    def _write_acl(self, doc: DocumentRecord) -> None:
        rows = [(doc.id, "user", u) for u in set(doc.allowed_users)]
        rows += [(doc.id, "group", g) for g in set(doc.allowed_groups)]
        self._conn.executemany(
            "INSERT INTO document_acl (doc_id, principal_type, principal) VALUES (?, ?, ?)", rows
        )

    def delete_document(self, doc_id: str) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
            return cur.rowcount > 0

    def iter_chunks(self) -> Iterator[tuple[Chunk, str, np.ndarray]]:
        """(chunk, titre du document, embedding) — pour reconstruire l'index au démarrage."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT c.*, d.title AS doc_title FROM chunks c JOIN documents d ON d.id = c.doc_id"
            ).fetchall()
        for r in rows:
            yield (
                Chunk(r["id"], r["doc_id"], r["position"], r["text"], json.loads(r["metadata"])),
                r["doc_title"] or "",
                np.frombuffer(r["embedding"], dtype=np.float32),
            )

    def get_document_chunks(self, doc_id: str) -> tuple[list[Chunk], np.ndarray]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM chunks WHERE doc_id = ? ORDER BY position", (doc_id,)).fetchall()
        chunks = [Chunk(r["id"], r["doc_id"], r["position"], r["text"], json.loads(r["metadata"])) for r in rows]
        vectors = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows]) if rows else \
            np.zeros((0, 0), dtype=np.float32)
        return chunks, vectors

    def get_chunks(self, chunk_ids: list[str]) -> dict[str, tuple[Chunk, DocumentRecord]]:
        if not chunk_ids:
            return {}
        with self._lock:
            placeholders = ",".join("?" * len(chunk_ids))
            rows = self._conn.execute(
                f"SELECT c.id, c.doc_id, c.position, c.text, c.metadata, d.title, d.uri, d.source, "
                f"d.metadata AS doc_metadata FROM chunks c JOIN documents d ON d.id = c.doc_id "
                f"WHERE c.id IN ({placeholders})",
                chunk_ids,
            ).fetchall()
        out = {}
        for r in rows:
            chunk = Chunk(r["id"], r["doc_id"], r["position"], r["text"], json.loads(r["metadata"]))
            doc = DocumentRecord(r["doc_id"], r["source"], r["title"] or "", r["uri"], "", [], [],
                                 json.loads(r["doc_metadata"]))
            out[r["id"]] = (chunk, doc)
        return out

    # Contrôle d'accès
    def allowed_doc_ids(self, principal: Principal, filters: dict[str, Any] | None = None) -> set[str]:
        """Documents lisibles par l'utilisateur, après application des filtres de métadonnées.

        Seuls ces documents sont ensuite candidats à la recherche.
        """
        groups = sorted(principal.effective_groups)
        params: list[Any] = [principal.user_id, *groups]
        sql = (
            "SELECT DISTINCT a.doc_id FROM document_acl a JOIN documents d ON d.id = a.doc_id "
            f"WHERE ((a.principal_type = 'user' AND a.principal = ?) "
            f"OR (a.principal_type = 'group' AND a.principal IN ({','.join('?' * len(groups))})))"
        )
        for key, value in (filters or {}).items():
            if key == "source":
                column = "d.source"
            elif _META_KEY_RE.match(key):
                column = f"json_extract(d.metadata, '$.{key}')"
            else:
                raise ValueError(f"Clé de filtre invalide : {key!r}")
            if isinstance(value, list | tuple):
                if not value:
                    return set()
                sql += f" AND {column} IN ({','.join('?' * len(value))})"
                params.extend(value)
            else:
                sql += f" AND {column} = ?"
                params.append(value)
        with self._lock:
            return {r[0] for r in self._conn.execute(sql, params).fetchall()}

    def can_read(self, principal: Principal, doc_id: str) -> bool:
        groups = sorted(principal.effective_groups)
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM document_acl WHERE doc_id = ? AND ((principal_type = 'user' AND principal = ?) "
                f"OR (principal_type = 'group' AND principal IN ({','.join('?' * len(groups))}))) LIMIT 1",
                [doc_id, principal.user_id, *groups],
            ).fetchone()
        return row is not None

    def find_documents_containing(self, term: str, limit: int = 100) -> list[str]:
        """Aide au DPO : documents mentionnant une personne (droit d'accès / d'effacement)."""
        escaped = term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        with self._lock:
            rows = self._conn.execute(
                "SELECT DISTINCT doc_id FROM chunks WHERE text LIKE ? ESCAPE '\\' LIMIT ?",
                (f"%{escaped}%", limit),
            ).fetchall()
        return [r[0] for r in rows]

    # Traces
    def save_trace(self, trace: dict[str, Any]) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO traces (id, ts, user_id, payload, latency_ms, cost) VALUES (?, ?, ?, ?, ?, ?)",
                (trace["id"], trace["ts"], trace.get("user_id"), json.dumps(trace, ensure_ascii=False),
                 trace.get("latency_ms"), trace.get("cost")),
            )

    def get_trace(self, trace_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT payload FROM traces WHERE id = ?", (trace_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def trace_owner(self, trace_id: str) -> str | None:
        with self._lock:
            row = self._conn.execute("SELECT user_id FROM traces WHERE id = ?", (trace_id,)).fetchone()
        return row[0] if row else None

    def list_traces(self, limit: int = 50, user_id: str | None = None,
                    abstained: bool | None = None) -> list[dict[str, Any]]:
        sql = ("SELECT t.payload, (SELECT rating FROM feedback f WHERE f.trace_id = t.id "
               "ORDER BY f.ts DESC LIMIT 1) AS rating FROM traces t")
        params: list[Any] = []
        if user_id:
            sql += " WHERE t.user_id = ?"
            params.append(user_id)
        sql += " ORDER BY t.ts DESC LIMIT ?"
        params.append(limit * 4 if abstained is not None else limit)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        out = []
        for row in rows:
            t = json.loads(row["payload"])
            if abstained is not None and bool(t.get("abstained")) != abstained:
                continue
            out.append({
                "id": t["id"], "ts": t["ts"], "user_id": t.get("user_id"), "mode": t.get("mode"),
                "query": t.get("query_redacted"), "latency_ms": t.get("latency_ms"),
                "abstained": t.get("abstained"), "abstain_reason": t.get("abstain_reason"),
                "model": t.get("model"), "tokens": t.get("tokens"), "cost": t.get("cost", 0.0),
                "retrieved": len(t.get("retrieved", [])), "cited_doc_ids": t.get("cited_doc_ids", []),
                "error": t.get("error"), "rating": row["rating"],
            })
            if len(out) >= limit:
                break
        return out

    def purge_traces(self, older_than_ts: float) -> int:
        with self._lock, self._conn:
            ids = [r[0] for r in self._conn.execute("SELECT id FROM traces WHERE ts < ?", (older_than_ts,))]
            self._conn.execute("DELETE FROM traces WHERE ts < ?", (older_than_ts,))
            if ids:
                self._conn.execute(
                    f"DELETE FROM feedback WHERE trace_id IN ({','.join('?' * len(ids))})", ids
                )
            return len(ids)

    def delete_user_data(self, user_id: str) -> dict[str, int]:
        """Droit à l'effacement d'un utilisateur : ses requêtes et ses retours."""
        with self._lock, self._conn:
            t = self._conn.execute("DELETE FROM traces WHERE user_id = ?", (user_id,)).rowcount
            f = self._conn.execute("DELETE FROM feedback WHERE user_id = ?", (user_id,)).rowcount
        return {"traces": t, "feedback": f}

    def metrics(self, window: int = 1000) -> dict[str, Any]:
        """Indicateurs agrégés sur les `window` dernières requêtes."""
        with self._lock:
            payloads = [json.loads(r[0]) for r in self._conn.execute(
                "SELECT payload FROM traces ORDER BY ts DESC LIMIT ?", (window,))]
            fb = self._conn.execute("SELECT SUM(rating = 1) AS up, SUM(rating = -1) AS down FROM feedback").fetchone()
            docs = self._conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            chunks = self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

        n = len(payloads)
        latencies = sorted(p.get("latency_ms", 0.0) for p in payloads)

        def pct(q: float) -> float:
            return round(latencies[min(n - 1, int(q * n))], 1) if n else 0.0

        reasons: dict[str, int] = {}
        stages: dict[str, list[float]] = {}
        cited: dict[str, int] = {}
        tokens_in = tokens_out = errors = 0
        for p in payloads:
            if p.get("abstained"):
                key = p.get("abstain_reason") or "autre"
                reasons[key] = reasons.get(key, 0) + 1
            if p.get("error"):
                errors += 1
            for span in p.get("spans", []):
                stages.setdefault(span["name"], []).append(span["ms"])
            for doc_id in p.get("cited_doc_ids", []):
                cited[doc_id] = cited.get(doc_id, 0) + 1
            tokens_in += (p.get("tokens") or {}).get("input", 0)
            tokens_out += (p.get("tokens") or {}).get("output", 0)

        up, down = fb["up"] or 0, fb["down"] or 0
        total_cost = sum(p.get("cost", 0.0) for p in payloads)
        return {
            "documents": docs,
            "chunks": chunks,
            "queries": n,
            "latency_ms": {"avg": round(sum(latencies) / n, 1) if n else 0.0, "p50": pct(0.5), "p95": pct(0.95)},
            "stage_avg_ms": {k: round(sum(v) / len(v), 2) for k, v in stages.items()},
            "abstention_rate": round(sum(reasons.values()) / n, 3) if n else 0.0,
            "abstention_reasons": reasons,
            "errors": errors,
            "tokens": {"input": tokens_in, "output": tokens_out},
            "cost": {"total": round(total_cost, 6), "per_query": round(total_cost / n, 6) if n else 0.0},
            "feedback": {"up": up, "down": down,
                         "satisfaction": round(up / (up + down), 3) if up + down else None},
            "top_documents": sorted(cited.items(), key=lambda kv: kv[1], reverse=True)[:10],
        }

    # Retours
    def trace_feedback(self, trace_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT rating, comment, ts FROM feedback WHERE trace_id = ? ORDER BY ts", (trace_id,)).fetchall()
        return [dict(r) for r in rows]

    def add_feedback(self, trace_id: str, user_id: str, rating: int, comment: str | None) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO feedback (trace_id, user_id, rating, comment, ts) VALUES (?, ?, ?, ?, ?)",
                (trace_id, user_id, rating, comment, time.time()),
            )

    # Audit (bas niveau)
    def last_audit_hash(self) -> str:
        with self._lock:
            row = self._conn.execute("SELECT hash FROM audit_log ORDER BY id DESC LIMIT 1").fetchone()
        return row[0] if row else "0" * 64

    def insert_audit(self, entry: dict[str, Any], prev_hash: str, entry_hash: str) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT INTO audit_log (ts, actor, action, resource, details, prev_hash, hash)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (entry["ts"], entry["actor"], entry["action"], entry["resource"],
                 json.dumps(entry["details"], ensure_ascii=False, sort_keys=True), prev_hash, entry_hash),
            )

    def iter_audit(self, limit: int | None = None) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM audit_log ORDER BY id").fetchall()
        out = [dict(r) | {"details": json.loads(r["details"])} for r in rows]
        return out[-limit:] if limit else out

    @property
    def lock(self) -> threading.RLock:
        return self._lock
