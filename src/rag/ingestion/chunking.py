"""Découpage récursif : paragraphes → phrases → caractères, avec chevauchement.

Les chunks ne traversent pas les pages, pour que la citation renvoie à la bonne page.
"""

from __future__ import annotations

import re
from typing import Any

from ..text import split_sentences

_PARA_RE = re.compile(r"\n\s*\n")


def _units(text: str, size: int) -> list[str]:
    units: list[str] = []
    for para in _PARA_RE.split(text):
        para = para.strip()
        if not para:
            continue
        if len(para) <= size:
            units.append(para)
            continue
        for sent in split_sentences(para):
            while len(sent) > size:  # phrase démesurée : découpe dure
                cut = sent.rfind(" ", 0, size)
                cut = cut if cut > size // 2 else size
                units.append(sent[:cut].strip())
                sent = sent[cut:].strip()
            if sent:
                units.append(sent)
    return units


def chunk_text(text: str, size: int = 1000, overlap: int = 150) -> list[str]:
    if overlap >= size:
        raise ValueError("chunk_overlap doit être inférieur à chunk_size")
    chunks: list[str] = []
    current: list[str] = []
    length = 0
    for unit in _units(text, size):
        if current and length + len(unit) + 1 > size:
            chunks.append("\n".join(current))
            # Chevauchement : on reprend les dernières unités dans la limite de `overlap`.
            carry: list[str] = []
            carry_len = 0
            for u in reversed(current):
                if carry_len + len(u) > overlap:
                    break
                carry.insert(0, u)
                carry_len += len(u) + 1
            current, length = carry, carry_len
        current.append(unit)
        length += len(unit) + 1
    if current:
        chunks.append("\n".join(current))
    return chunks


def chunk_pages(pages: list[tuple[int | None, str]], size: int, overlap: int) -> list[tuple[str, dict[str, Any]]]:
    out = []
    for page, text in pages:
        for chunk in chunk_text(text, size, overlap):
            out.append((chunk, {"page": page} if page is not None else {}))
    return out
