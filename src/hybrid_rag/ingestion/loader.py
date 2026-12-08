"""Document loaders for Markdown, plain text, JSON, and PDF files."""

from __future__ import annotations

import json
import re
from pathlib import Path

from pypdf import PdfReader

from hybrid_rag.models import Document


_DOC_ID_RE = re.compile(r"\*\*Document ID:\*\*\s*`([^`]+)`")
_H1_RE = re.compile(r"^#\s+(.+)$", re.MULTILINE)


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", name.strip().lower()).strip("-")
    return slug or "document"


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
    elif ext == ".json":
        payload = json.loads(raw_bytes.decode("utf-8"))
        if isinstance(payload, dict) and "content" in payload:
            return Document(
                doc_id=str(payload.get("doc_id") or _slugify(stem)),
                title=str(payload.get("title") or stem),
                source=filename,
                content=str(payload["content"]),
                doc_type="json",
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
    )


def load_corpus_directory(corpus_dir: str | Path) -> list[Document]:
    """Load all supported documents from a directory recursively."""
    root = Path(corpus_dir)
    if not root.exists():
        return []

    supported = {".md", ".markdown", ".txt", ".pdf", ".json"}
    docs: list[Document] = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in supported:
            docs.append(load_document_from_bytes(path.name, path.read_bytes()))
    return docs
