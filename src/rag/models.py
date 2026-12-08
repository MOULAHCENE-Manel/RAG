"""Objets métier partagés."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

EVERYONE = "*"  # groupe implicite : tout utilisateur authentifié


@dataclass(frozen=True)
class Principal:
    """Identité de l'appelant, issue du jeton SSO."""

    user_id: str
    groups: frozenset[str] = frozenset()
    roles: frozenset[str] = frozenset()

    @property
    def effective_groups(self) -> frozenset[str]:
        return self.groups | {EVERYONE}


@dataclass
class SourceDocument:
    """Document tel que fourni par un connecteur, avec les droits de la source."""

    id: str
    source: str
    title: str
    pages: list[tuple[int | None, str]]
    uri: str | None = None
    allowed_users: list[str] = field(default_factory=list)
    allowed_groups: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return "\n\n".join(t for _, t in self.pages)


@dataclass
class DocumentRecord:
    id: str
    source: str
    title: str
    uri: str | None
    content_hash: str
    allowed_users: list[str]
    allowed_groups: list[str]
    metadata: dict[str, Any]
    created_at: float = 0.0
    updated_at: float = 0.0


@dataclass
class Chunk:
    id: str
    doc_id: str
    position: int
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchHit:
    chunk_id: str
    doc_id: str
    text: str
    title: str
    uri: str | None
    metadata: dict[str, Any]
    score: float = 0.0
    scores: dict[str, float] = field(default_factory=dict)
