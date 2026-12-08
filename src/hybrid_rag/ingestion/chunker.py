"""Markdown-section-aware recursive text chunker."""

from __future__ import annotations

import re

from hybrid_rag.models import Chunk, Document


_HEADER_RE = re.compile(r"^(#{1,4})\s+(.+)$", re.MULTILINE)


def _split_by_sections(text: str, default_section: str) -> list[tuple[str, str, int]]:
    """Split markdown text into (section_title, section_body, start_offset) tuples."""
    matches = list(_HEADER_RE.finditer(text))
    if not matches:
        return [(default_section, text.strip(), 0)]

    sections: list[tuple[str, str, int]] = []
    if matches[0].start() > 0:
        preamble = text[: matches[0].start()].strip()
        if preamble:
            sections.append((default_section, preamble, 0))

    for idx, match in enumerate(matches):
        section_title = match.group(2).strip()
        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if body:
            sections.append((section_title, body, start))
    return sections


def _window_text(text: str, chunk_size: int, overlap: int) -> list[tuple[str, int, int]]:
    """Split a section into overlapping character windows respecting line/word boundaries."""
    if len(text) <= chunk_size:
        return [(text, 0, len(text))]

    windows: list[tuple[str, int, int]] = []
    start = 0
    step_floor = max(chunk_size // 3, 50)

    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            # Prefer breaking at paragraph, newline, or space near window end
            split_at = text.rfind("\n\n", start + step_floor, end)
            if split_at == -1:
                split_at = text.rfind("\n", start + step_floor, end)
            if split_at == -1:
                split_at = text.rfind(" ", start + step_floor, end)
            if split_at != -1:
                end = split_at

        snippet = text[start:end].strip()
        if snippet:
            windows.append((snippet, start, end))

        if end >= len(text):
            break
        next_start = max(end - overlap, start + step_floor)
        start = next_start

    return windows


def chunk_document(
    doc: Document,
    chunk_size: int = 450,
    chunk_overlap: int = 80,
) -> list[Chunk]:
    """Chunk a document preserving Markdown section headers and character offsets."""
    sections = _split_by_sections(doc.content, default_section=doc.title)
    chunks: list[Chunk] = []
    chunk_idx = 0

    for section_title, body, sec_offset in sections:
        for snippet, rel_start, rel_end in _window_text(body, chunk_size, chunk_overlap):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}#c{chunk_idx}",
                    doc_id=doc.doc_id,
                    title=doc.title,
                    source=doc.source,
                    section=section_title,
                    chunk_index=chunk_idx,
                    text=snippet,
                    char_start=sec_offset + rel_start,
                    char_end=sec_offset + rel_end,
                )
            )
            chunk_idx += 1

    return chunks


def chunk_documents(
    docs: list[Document],
    chunk_size: int = 450,
    chunk_overlap: int = 80,
) -> list[Chunk]:
    """Chunk a batch of documents."""
    all_chunks: list[Chunk] = []
    for doc in docs:
        all_chunks.extend(chunk_document(doc, chunk_size=chunk_size, chunk_overlap=chunk_overlap))
    return all_chunks
