"""Extraction de texte : PDF, Word, e-mails, HTML, Markdown, texte."""

from __future__ import annotations

import email
from email import policy
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

Pages = list[tuple[int | None, str]]

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".eml", ".html", ".htm", ".md", ".txt"}


class _HTMLText(HTMLParser):
    _SKIP = {"script", "style", "noscript", "head"}
    _BLOCK = {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "section", "article", "table"}

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.title = ""
        self._skip = 0
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        if tag == "title":
            self._in_title = True
        if tag in self._SKIP:
            self._skip += 1
        if tag in self._BLOCK:
            self.parts.append("\n\n" if tag not in ("br", "li") else "\n")
        if tag == "li":
            self.parts.append("- ")

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
        if tag in self._SKIP and self._skip:
            self._skip -= 1
        if tag in self._BLOCK:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data.strip()
        elif not self._skip:
            self.parts.append(data)


def html_to_text(html: str) -> tuple[str, str]:
    parser = _HTMLText()
    parser.feed(html)
    text = "".join(parser.parts)
    lines = [" ".join(line.split()) for line in text.splitlines()]
    cleaned, blank = [], 0
    for line in lines:
        blank = blank + 1 if not line else 0
        if blank <= 1:
            cleaned.append(line)
    return parser.title, "\n".join(cleaned).strip()


def _load_pdf(path: Path) -> tuple[str, Pages, dict[str, Any]]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = [(i + 1, (p.extract_text() or "").strip()) for i, p in enumerate(reader.pages)]
    meta = reader.metadata or {}
    title = (meta.get("/Title") if meta else None) or path.stem
    return str(title), [p for p in pages if p[1]], {"type": "pdf", "pages": len(reader.pages)}


def _load_docx(path: Path) -> tuple[str, Pages, dict[str, Any]]:
    import docx

    d = docx.Document(str(path))
    paras = [p.text for p in d.paragraphs if p.text.strip()]
    for table in d.tables:
        for row in table.rows:
            paras.append(" | ".join(c.text.strip() for c in row.cells))
    title = d.core_properties.title or path.stem
    return title, [(None, "\n\n".join(paras))], {"type": "docx"}


def _load_eml(path: Path) -> tuple[str, Pages, dict[str, Any]]:
    msg = email.message_from_bytes(path.read_bytes(), policy=policy.default)
    body_part = msg.get_body(preferencelist=("plain", "html"))
    body = body_part.get_content() if body_part else ""
    if body_part is not None and body_part.get_content_type() == "text/html":
        body = html_to_text(body)[1]
    subject = str(msg.get("subject", "")) or path.stem
    header = f"Objet : {subject}\nDe : {msg.get('from', '')}\nÀ : {msg.get('to', '')}\nDate : {msg.get('date', '')}"
    meta = {"type": "email", "from": str(msg.get("from", "")), "date": str(msg.get("date", ""))}
    return subject, [(None, f"{header}\n\n{body.strip()}")], meta


def load_file(path: str | Path) -> tuple[str, Pages, dict[str, Any]]:
    """Retourne (titre, pages, métadonnées)."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".pdf":
        return _load_pdf(path)
    if ext == ".docx":
        return _load_docx(path)
    if ext == ".eml":
        return _load_eml(path)
    raw = path.read_text(encoding="utf-8", errors="replace")
    if ext in (".html", ".htm"):
        title, text = html_to_text(raw)
        return title or path.stem, [(None, text)], {"type": "html"}
    if ext in (".md", ".txt"):
        title = path.stem.replace("_", " ")
        for line in raw.splitlines():
            if line.startswith("# "):
                title = line[2:].strip()
                break
        return title, [(None, raw)], {"type": ext[1:]}
    raise ValueError(f"Format non pris en charge : {ext}")
