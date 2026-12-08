"""Index en mémoire : BM25 (lexical) + vecteurs (sémantique), mis à jour de façon incrémentale.

Les deux index acceptent un ensemble `allowed` de chunks autorisés : les chunks hors droits ne
sont jamais scorés ni classés (filtrage AVANT la recherche, pas après la génération).
Pour de gros volumes, remplacer VectorIndex par Qdrant / pgvector / OpenSearch en poussant le
même filtre dans le moteur (payload filter / clause WHERE).
"""

from __future__ import annotations

import heapq
import math
import threading
from collections import Counter, defaultdict

import numpy as np

from ..models import Chunk
from ..storage import Store
from ..text import tokenize


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.postings: dict[str, dict[str, int]] = defaultdict(dict)
        self.doc_len: dict[str, int] = {}
        self.chunk_terms: dict[str, list[str]] = {}
        self.total_len = 0

    def add(self, chunk_id: str, text: str) -> None:
        if chunk_id in self.doc_len:
            self.remove(chunk_id)
        tf = Counter(tokenize(text))
        for term, count in tf.items():
            self.postings[term][chunk_id] = count
        self.chunk_terms[chunk_id] = list(tf)
        length = sum(tf.values())
        self.doc_len[chunk_id] = length
        self.total_len += length

    def remove(self, chunk_id: str) -> None:
        for term in self.chunk_terms.pop(chunk_id, []):
            post = self.postings.get(term)
            if post is not None:
                post.pop(chunk_id, None)
                if not post:
                    del self.postings[term]
        self.total_len -= self.doc_len.pop(chunk_id, 0)

    def idf(self, term: str) -> float:
        n = len(self.postings.get(term, ()))
        big_n = len(self.doc_len)
        return math.log(1 + (big_n - n + 0.5) / (n + 0.5))

    def search(self, query: str, allowed: set[str] | None, k: int) -> list[tuple[str, float]]:
        if not self.doc_len:
            return []
        avgdl = self.total_len / len(self.doc_len) or 1.0
        scores: dict[str, float] = defaultdict(float)
        for term in set(tokenize(query)):
            post = self.postings.get(term)
            if not post:
                continue
            idf = self.idf(term)
            for cid, tf in post.items():
                if allowed is not None and cid not in allowed:
                    continue  # hors droits : jamais scoré
                norm = tf + self.k1 * (1 - self.b + self.b * self.doc_len[cid] / avgdl)
                scores[cid] += idf * tf * (self.k1 + 1) / norm
        return heapq.nlargest(k, scores.items(), key=lambda kv: kv[1])


class VectorIndex:
    def __init__(self) -> None:
        self.ids: list[str] = []
        self.pos: dict[str, int] = {}
        self.vectors: list[np.ndarray] = []
        self._matrix: np.ndarray | None = None

    def add(self, chunk_id: str, vector: np.ndarray) -> None:
        vector = np.asarray(vector, dtype=np.float32)
        if chunk_id in self.pos:
            self.vectors[self.pos[chunk_id]] = vector
        else:
            self.pos[chunk_id] = len(self.ids)
            self.ids.append(chunk_id)
            self.vectors.append(vector)
        self._matrix = None

    def remove(self, chunk_id: str) -> None:
        i = self.pos.pop(chunk_id, None)
        if i is None:
            return
        last = len(self.ids) - 1
        if i != last:  # swap-remove en O(1)
            self.ids[i], self.vectors[i] = self.ids[last], self.vectors[last]
            self.pos[self.ids[i]] = i
        self.ids.pop()
        self.vectors.pop()
        self._matrix = None

    def _get_matrix(self) -> np.ndarray:
        if self._matrix is None:
            self._matrix = np.stack(self.vectors) if self.vectors else np.zeros((0, 1), dtype=np.float32)
        return self._matrix

    def search(self, query_vec: np.ndarray, allowed: set[str] | None, k: int) -> list[tuple[str, float]]:
        if not self.ids:
            return []
        matrix = self._get_matrix()
        if allowed is None:
            rows = np.arange(len(self.ids))
        else:
            rows = np.fromiter((self.pos[c] for c in allowed if c in self.pos), dtype=np.int64)
            if rows.size == 0:
                return []
        sims = matrix[rows] @ np.asarray(query_vec, dtype=np.float32)
        k = min(k, rows.size)
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top])]
        return [(self.ids[rows[i]], float(sims[i])) for i in top]


class HybridIndex:
    def __init__(self) -> None:
        self.bm25 = BM25Index()
        self.vectors = VectorIndex()
        self.doc_chunks: dict[str, set[str]] = defaultdict(set)
        self._lock = threading.RLock()

    @staticmethod
    def index_text(title: str, text: str) -> str:
        # « Contextual chunking » : le titre du document enrichit chaque chunk.
        return f"{title}\n{text}" if title else text

    def add_document(self, doc_id: str, title: str, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        with self._lock:
            self.remove_document(doc_id)
            for chunk, vec in zip(chunks, embeddings, strict=True):
                self.bm25.add(chunk.id, self.index_text(title, chunk.text))
                self.vectors.add(chunk.id, vec)
                self.doc_chunks[doc_id].add(chunk.id)

    def remove_document(self, doc_id: str) -> None:
        with self._lock:
            for cid in self.doc_chunks.pop(doc_id, set()):
                self.bm25.remove(cid)
                self.vectors.remove(cid)

    def chunk_ids_for_docs(self, doc_ids: set[str]) -> set[str]:
        with self._lock:
            out: set[str] = set()
            for d in doc_ids:
                out |= self.doc_chunks.get(d, set())
            return out

    def load_from_store(self, store: Store) -> int:
        with self._lock:
            n = 0
            for chunk, title, vec in store.iter_chunks():
                self.bm25.add(chunk.id, self.index_text(title, chunk.text))
                self.vectors.add(chunk.id, vec)
                self.doc_chunks[chunk.doc_id].add(chunk.id)
                n += 1
            return n

    @property
    def lock(self) -> threading.RLock:
        return self._lock
