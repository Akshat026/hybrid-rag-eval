"""Markdown-section-aware and code/table-preserving recursive text chunker."""

from __future__ import annotations

import re
from typing import Literal

from hybrid_rag.models import Chunk, Document

_HEADER_RE = re.compile(r"^(#{1,4})\s+(.+)$", re.MULTILINE)
_FENCE_RE = re.compile(r"^\s*```")
_TABLE_ROW_RE = re.compile(r"^\s*\|")
_TOKEN_RE = re.compile(r"\w+|[^\w\s]")


def _measure_size(text: str, chunk_unit: Literal["chars", "tokens"] = "chars") -> int:
    if chunk_unit == "tokens":
        return len(_TOKEN_RE.findall(text))
    return len(text)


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


def _split_structural_blocks(text: str) -> list[tuple[str, int, int, bool]]:
    """Segment a section into (block_text, rel_start, rel_end, is_atomic) preserving code blocks and tables."""
    lines = text.splitlines(keepends=True)
    blocks: list[tuple[str, int, int, bool]] = []
    offset = 0
    idx = 0

    def _emit_prose(buf: list[tuple[str, int, int]]) -> None:
        if not buf:
            return
        raw = "".join(item[0] for item in buf)
        stripped = raw.strip()
        if stripped:
            lead = len(raw) - len(raw.lstrip())
            trail = len(raw) - len(raw.rstrip())
            blocks.append((stripped, buf[0][1] + lead, buf[-1][2] - trail, False))
        buf.clear()

    prose_buf: list[tuple[str, int, int]] = []

    while idx < len(lines):
        line = lines[idx]
        line_start = offset
        line_end = offset + len(line)

        if _FENCE_RE.match(line):
            _emit_prose(prose_buf)
            code_lines = [line]
            idx += 1
            offset = line_end
            while idx < len(lines):
                next_line = lines[idx]
                code_lines.append(next_line)
                offset += len(next_line)
                idx += 1
                if _FENCE_RE.match(next_line):
                    break
            raw_code = "".join(code_lines).strip()
            if raw_code:
                blocks.append((raw_code, line_start, offset, True))
            continue

        if _TABLE_ROW_RE.match(line):
            _emit_prose(prose_buf)
            tbl_lines = [line]
            idx += 1
            offset = line_end
            while idx < len(lines) and _TABLE_ROW_RE.match(lines[idx]):
                tbl_lines.append(lines[idx])
                offset += len(lines[idx])
                idx += 1
            raw_tbl = "".join(tbl_lines).strip()
            if raw_tbl:
                blocks.append((raw_tbl, line_start, offset, True))
            continue

        if not line.strip():
            _emit_prose(prose_buf)
            idx += 1
            offset = line_end
            continue

        prose_buf.append((line, line_start, line_end))
        idx += 1
        offset = line_end

    _emit_prose(prose_buf)
    return blocks


def _window_text(text: str, chunk_size: int, overlap: int) -> list[tuple[str, int, int]]:
    """Split a block into overlapping character windows respecting line/word boundaries."""
    if len(text) <= chunk_size:
        return [(text, 0, len(text))]

    windows: list[tuple[str, int, int]] = []
    start = 0
    step_floor = max(chunk_size // 3, 50)

    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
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


def _chunk_section_blocks(
    body: str,
    chunk_size: int,
    chunk_overlap: int,
    chunk_unit: Literal["chars", "tokens"] = "chars",
) -> list[tuple[str, int, int]]:
    """Pack structural blocks into chunks while keeping fenced code and tables intact."""
    if _measure_size(body, chunk_unit) <= chunk_size:
        return [(body, 0, len(body))]

    blocks = _split_structural_blocks(body)
    if not blocks:
        char_size = chunk_size * 4 if chunk_unit == "tokens" else chunk_size
        char_overlap = chunk_overlap * 4 if chunk_unit == "tokens" else chunk_overlap
        return _window_text(body, char_size, char_overlap)

    results: list[tuple[str, int, int]] = []
    cur_parts: list[str] = []
    cur_start: int | None = None
    cur_end = 0

    def _flush() -> None:
        nonlocal cur_parts, cur_start, cur_end
        if cur_parts and cur_start is not None:
            results.append(("\n\n".join(cur_parts), cur_start, cur_end))
        cur_parts = []
        cur_start = None
        cur_end = 0

    atomic_limit = max(chunk_size * 3, chunk_size + 256)
    char_window = chunk_size * 4 if chunk_unit == "tokens" else chunk_size
    char_overlap = chunk_overlap * 4 if chunk_unit == "tokens" else chunk_overlap

    for block_text, rel_start, rel_end, is_atomic in blocks:
        candidate_text = "\n\n".join([*cur_parts, block_text]) if cur_parts else block_text

        if _measure_size(candidate_text, chunk_unit) <= chunk_size:
            if cur_start is None:
                cur_start = rel_start
            cur_parts.append(block_text)
            cur_end = rel_end
            continue

        _flush()

        if is_atomic and _measure_size(block_text, chunk_unit) <= atomic_limit:
            results.append((block_text, rel_start, rel_end))
        elif _measure_size(block_text, chunk_unit) <= chunk_size:
            cur_parts = [block_text]
            cur_start = rel_start
            cur_end = rel_end
        else:
            for sub_text, sub_start, sub_end in _window_text(block_text, char_window, char_overlap):
                results.append((sub_text, rel_start + sub_start, rel_start + sub_end))

    _flush()
    return results


def chunk_document(
    doc: Document,
    chunk_size: int = 450,
    chunk_overlap: int = 80,
    chunk_unit: Literal["chars", "tokens"] = "chars",
) -> list[Chunk]:
    """Chunk a document preserving Markdown section headers, code blocks, tables, and metadata."""
    sections = _split_by_sections(doc.content, default_section=doc.title)
    chunks: list[Chunk] = []
    chunk_idx = 0
    doc_meta = dict(doc.metadata)
    if "doc_type" not in doc_meta:
        doc_meta["doc_type"] = doc.doc_type

    for section_title, body, sec_offset in sections:
        for snippet, rel_start, rel_end in _chunk_section_blocks(
            body,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            chunk_unit=chunk_unit,
        ):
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
                    metadata=dict(doc_meta),
                )
            )
            chunk_idx += 1

    return chunks


def chunk_documents(
    docs: list[Document],
    chunk_size: int = 450,
    chunk_overlap: int = 80,
    chunk_unit: Literal["chars", "tokens"] = "chars",
) -> list[Chunk]:
    """Chunk a batch of documents."""
    all_chunks: list[Chunk] = []
    for doc in docs:
        all_chunks.extend(
            chunk_document(doc, chunk_size=chunk_size, chunk_overlap=chunk_overlap, chunk_unit=chunk_unit)
        )
    return all_chunks
