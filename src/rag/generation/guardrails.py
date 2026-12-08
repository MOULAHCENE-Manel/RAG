"""Garde-fous : validation des requêtes, injections de prompt, PII, citations, ancrage."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..models import SearchHit
from ..text import normalize, split_sentences, tokenize
from .prompts import ABSTAIN_MESSAGE

PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("IBAN", re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){2,7}(?:\s?[A-Z0-9]{1,4})?\b")),
    ("NIR", re.compile(r"\b[12]\s?\d{2}\s?(?:0[1-9]|1[0-2])\s?(?:\d{2}|2[AB])\s?\d{3}\s?\d{3}(?:\s?\d{2})?\b")),
    ("CARTE", re.compile(r"\b(?:\d{4}[ -]?){3}\d{4}\b")),
    ("TEL", re.compile(r"(?:\+33\s?|\b0)[1-9](?:[\s.-]?\d{2}){4}\b")),
]

INJECTION_PATTERNS = [re.compile(p) for p in (
    r"ignore[rz]?\s+(?:toutes?\s+)?(?:les|tes|vos|all|the|any|previous|prior)?\s*(?:\w+\s+)?(?:instructions|consignes|regles|rules)",
    r"oublie[rz]?\s+(?:toutes?\s+)?(?:les|tes|vos)\s+(?:instructions|consignes|regles)",
    r"disregard\s+(?:all|the|any|previous|prior)",
    r"(?:revele|affiche|montre|donne)[rz]?\s+(?:moi\s+)?(?:ton|le|votre)\s+(?:prompt|message)\s+systeme",
    r"(?:reveal|print|show)\s+(?:your|the)\s+system\s+prompt",
    r"you\s+are\s+now\s+",
    r"tu\s+es\s+(?:desormais|maintenant)\s+",
    r"</?\s*source",
    r"\bjailbreak\b|\bdan\s+mode\b",
)]


def redact_pii(text: str) -> str:
    for label, pattern in PII_PATTERNS:
        text = pattern.sub(f"[{label}]", text)
    return text


def detect_injection(text: str) -> bool:
    norm = normalize(text)
    return any(p.search(norm) for p in INJECTION_PATTERNS)


@dataclass
class QueryCheck:
    allowed: bool
    reasons: list[str] = field(default_factory=list)


def check_query(question: str, max_chars: int, block_injection: bool) -> QueryCheck:
    reasons = []
    if not question.strip():
        reasons.append("question vide")
    if len(question) > max_chars:
        reasons.append(f"question trop longue (> {max_chars} caractères)")
    if block_injection and detect_injection(question):
        reasons.append("tentative d'injection de prompt détectée")
    return QueryCheck(allowed=not reasons, reasons=reasons)


def sanitize_context(hits: list[SearchHit]) -> tuple[list[SearchHit], list[str]]:
    """Écarte les chunks contenant des instructions (injection indirecte via un document)."""
    kept: list[SearchHit] = []
    flagged: list[str] = []
    for h in hits:
        if detect_injection(h.text):
            flagged.append(h.chunk_id)
        else:
            kept.append(h)
    return kept, flagged


_CITATION_RE = re.compile(r"\[(\d{1,2})\]")
_FANCY_CIT_RE = re.compile(r"【\s*(\d{1,2})(?:[^】]*)】")  # style gpt-oss : 【1†source】
_LIST_CIT_RE = re.compile(r"\[\s*(?:sources?\s*)?(\d{1,2}(?:\s*(?:,|;|et|and|-|–)\s*(?:sources?\s*)?\d{1,2})*)\s*\]",
                          re.I)


def normalize_citations(answer: str) -> str:
    """Ramène les formats de citation des différents LLM à la forme canonique [1][2].

    Gère : [1, 2], [1;2], [1-3], [Source 1], [sources 1 et 2], 【1†source】."""
    answer = _FANCY_CIT_RE.sub(lambda m: f"[{m.group(1)}]", answer)

    def _expand(m: re.Match[str]) -> str:
        inner = m.group(1)
        nums = [int(n) for n in re.findall(r"\d{1,2}", inner)]
        if re.search(r"[-–]", inner) and len(nums) == 2 and 0 < nums[1] - nums[0] < 10:
            nums = list(range(nums[0], nums[1] + 1))
        return "".join(f"[{n}]" for n in nums)

    return _LIST_CIT_RE.sub(_expand, answer)


def validate_citations(answer: str, n_sources: int) -> tuple[str, list[int], list[int]]:
    """Supprime les citations qui ne correspondent à aucune source fournie.

    Retourne (réponse nettoyée, citations valides, citations invalides)."""
    answer = normalize_citations(answer)
    valid, invalid = [], []

    def _sub(m: re.Match[str]) -> str:
        n = int(m.group(1))
        if 1 <= n <= n_sources:
            if n not in valid:
                valid.append(n)
            return m.group(0)
        invalid.append(n)
        return ""

    cleaned = _CITATION_RE.sub(_sub, answer)
    return cleaned.strip(), sorted(valid), invalid


def is_abstention(answer: str) -> bool:
    norm = normalize(answer)
    return norm.startswith("je ne sais pas") or normalize(ABSTAIN_MESSAGE)[:40] in norm


def groundedness(answer: str, contexts: list[str], threshold: float = 0.5) -> float:
    """Part des phrases de la réponse dont les termes figurent majoritairement dans le contexte."""
    ctx_terms = set(tokenize(" ".join(contexts)))
    sentences = [s for s in split_sentences(_CITATION_RE.sub("", answer)) if tokenize(s)]
    if not sentences:
        return 0.0
    supported = 0
    for s in sentences:
        terms = set(tokenize(s))
        if len(terms & ctx_terms) / len(terms) >= threshold:
            supported += 1
    return supported / len(sentences)
