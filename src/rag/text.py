"""Outils texte : normalisation, tokenisation FR/EN, découpage en phrases."""

from __future__ import annotations

import re
import unicodedata

STOPWORDS = frozenset(
    """
    a au aux avec ce ces cet cette dans de des du elle en et eux il ils je la le les leur leurs lui ma mais me
    meme mes moi mon ne nos notre nous on ou par pas pour qu que qui sa se ses son sur ta te tes toi ton tu un
    une vos votre vous est sont etre ete avoir ai as avons avez ont quel quelle quels quelles comment combien
    quoi dont ou si plus moins tres peut faut doit y c d j l m n s t
    the an and or of to in on for is are was were be been with by at as it this that these those what which
    who how when where why do does did can could should would from about into
    """.split()
)

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_SENT_RE = re.compile(r"(?<=[.!?;])\s+|\n+")


def normalize(text: str) -> str:
    """Minuscules + suppression des accents."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).lower()


def _stem(token: str) -> str:
    # Racinisation volontairement légère (pluriels) : robuste et prévisible.
    if len(token) > 3 and token.endswith(("s", "x")) and not token.isdigit():
        return token[:-1]
    return token


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    tokens = _TOKEN_RE.findall(normalize(text))
    out = []
    for tok in tokens:
        if remove_stopwords and (tok in STOPWORDS or len(tok) < 2):
            continue
        out.append(_stem(tok))
    return out


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENT_RE.split(text)]
    return [p for p in parts if p]
