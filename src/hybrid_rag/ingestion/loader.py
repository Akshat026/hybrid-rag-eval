"""Document loaders for Markdown, plain text, JSON, HTML, and PDF files."""

from __future__ import annotations

import json
import re
from html.parser import HTMLParser
from pathlib import Path

from pypdf import PdfReader

from hybrid_rag.models import Document

_DOC_ID_RE = re.compile(r"\*\*Document ID:\*\*\s*`([^`]+)`")
_H1_RE = re.compile(r"^#\s+(.+)$", re.MULTILINE)
_META_LINE_RE = re.compile(r"^\*\*(Service Scope|Owner|Tags|Service):\*\*\s*(.+?)\s*$", re.MULTILINE)


class _HTMLTextExtractor(HTMLParser):
    """Minimal HTML-to-Markdown-like text extractor stripping scripts and styles."""

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._in_title = False
        self.title: str = ""
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in {"script", "style", "noscript"}:
            self._skip_depth += 1
        elif t == "title":
            self._in_title = True
        elif self._skip_depth == 0:
            if t in {"h1", "h2", "h3", "h4"}:
                level = int(t[1])
                self._chunks.append(f"\n{'#' * level} ")
            elif t in {"p", "div", "li", "tr", "br"}:
                self._chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in {"script", "style", "noscript"} and self._skip_depth > 0:
            self._skip_depth -= 1
        elif t == "title":
            self._in_title = False
        elif self._skip_depth == 0 and t in {"h1", "h2", "h3", "h4", "p"}:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        elif self._skip_depth == 0:
            self._chunks.append(data)

    def get_text(self) -> str:
        raw = "".join(self._chunks)
        return re.sub(r"\n{3,}", "\n\n", raw).strip()


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", name.strip().lower()).strip("-")
    return slug or "document"


def _extract_markdown_metadata(content: str, doc_type: str) -> dict[str, str]:
    metadata: dict[str, str] = {"doc_type": doc_type}
    for match in _META_LINE_RE.finditer(content):
        key = match.group(1).strip().lower().replace(" ", "_")
        val = match.group(2).strip().strip("`")
        if val:
            metadata[key] = val
    return metadata


def load_document_from_bytes(filename: str, raw_bytes: bytes) -> Document:
    """Parse an uploaded file's bytes into a normalized Document."""
    ext = Path(filename).suffix.lower()
    stem = Path(filename).stem

    if ext == ".pdf":
        from io import BytesIO

        reader = PdfReader(BytesIO(raw_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        content = "\n\n".join(pages).strip()
        doc_type = "pdf"
    elif ext in {".html", ".htm"}:
        extractor = _HTMLTextExtractor()
        extractor.feed(raw_bytes.decode("utf-8", errors="replace"))
        content = extractor.get_text()
        if extractor.title.strip() and not _H1_RE.search(content):
            content = f"# {extractor.title.strip()}\n\n{content}".strip()
        doc_type = "html"
    elif ext == ".json":
        payload = json.loads(raw_bytes.decode("utf-8"))
        if isinstance(payload, dict) and "content" in payload:
            raw_meta = payload.get("metadata")
            metadata = {"doc_type": "json"}
            if isinstance(raw_meta, dict):
                metadata.update({str(k): str(v) for k, v in raw_meta.items() if v is not None})
            return Document(
                doc_id=str(payload.get("doc_id") or _slugify(stem)),
                title=str(payload.get("title") or stem),
                source=filename,
                content=str(payload["content"]),
                doc_type="json",
                metadata=metadata,
            )
        content = json.dumps(payload, indent=2)
        doc_type = "json"
    else:
        content = raw_bytes.decode("utf-8", errors="replace").strip()
        doc_type = "markdown" if ext in {".md", ".markdown"} else "text"

    doc_id_match = _DOC_ID_RE.search(content)
    title_match = _H1_RE.search(content)

    doc_id = doc_id_match.group(1).strip() if doc_id_match else _slugify(stem)
    title = title_match.group(1).strip() if title_match else stem.replace("_", " ").title()

    return Document(
        doc_id=doc_id,
        title=title,
        source=filename,
        content=content,
        doc_type=doc_type,
        metadata=_extract_markdown_metadata(content, doc_type=doc_type),
    )


def load_corpus_directory(corpus_dir: str | Path) -> list[Document]:
    """Load all supported documents from a directory recursively."""
    root = Path(corpus_dir)
    if not root.exists():
        return []

    supported = {".md", ".markdown", ".txt", ".pdf", ".json", ".html", ".htm"}
    docs: list[Document] = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in supported:
            docs.append(load_document_from_bytes(path.name, path.read_bytes()))
    return docs
