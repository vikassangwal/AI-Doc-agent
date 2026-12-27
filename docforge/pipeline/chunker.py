"""Smart RAG chunking engine with semantic, recursive, and sliding strategies."""

from __future__ import annotations

import re
from typing import Iterable

from docforge.core.schema import BlockType, ChunkResult, DocumentResult

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_TABLE_LINE_RE = re.compile(r"^\s*\|.*\|\s*$")


def _compute_metrics(text: str) -> tuple[int, int, int]:
    char_count = len(text)
    words = text.split()
    word_count = len(words)
    token_estimate = int(word_count * 1.3)
    return char_count, word_count, token_estimate


def _make_chunk(
    doc_id: str,
    index: int,
    text: str,
    strategy: str,
    heading: str | None = None,
    page: int = 1,
) -> ChunkResult:
    cleaned = text.strip()
    char_count, word_count, token_estimate = _compute_metrics(cleaned)
    return ChunkResult(
        chunk_id=f"{doc_id}_c{index:03d}",
        index=index,
        text=cleaned,
        heading=heading,
        page=page,
        char_count=char_count,
        word_count=word_count,
        token_estimate=token_estimate,
        strategy=strategy,
    )


def _split_recursive(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text recursively along paragraph, line, sentence, and space boundaries."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    separators = ["\n\n", "\n", ". ", " "]
    pieces = _recursive_pieces(text, separators, chunk_size)
    return _merge_pieces(pieces, chunk_size, chunk_overlap)


def _recursive_pieces(text: str, separators: list[str], chunk_size: int) -> list[str]:
    if len(text) <= chunk_size:
        return [text]

    if not separators:
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    sep = separators[0]
    rest = separators[1:]
    parts = text.split(sep)
    if len(parts) == 1:
        return _recursive_pieces(text, rest, chunk_size)

    result: list[str] = []
    for idx, part in enumerate(parts):
        # Preserve sentence period when splitting on ". "
        piece = f"{part}." if sep == ". " and idx < len(parts) - 1 else part
        if not piece:
            continue
        if len(piece) <= chunk_size:
            result.append(piece)
        else:
            result.extend(_recursive_pieces(piece, rest, chunk_size))
    return result


def _merge_pieces(pieces: Iterable[str], chunk_size: int, chunk_overlap: int) -> list[str]:
    chunks: list[str] = []
    current = ""

    for raw_piece in pieces:
        piece = raw_piece.strip()
        if not piece:
            continue

        if not current:
            current = piece
            continue

        joiner = "\n\n" if ("\n" in current or "\n" in piece) else " "
        candidate = f"{current}{joiner}{piece}"
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            chunks.append(current)
            if chunk_overlap > 0:
                overlap_text = current[-chunk_overlap:].lstrip()
                # Snap forward to a whitespace boundary if possible so we don't slice mid-word
                space_idx = overlap_text.find(" ")
                if 0 < space_idx < len(overlap_text) // 2:
                    overlap_text = overlap_text[space_idx + 1 :]
                if len(overlap_text) + 1 + len(piece) <= chunk_size:
                    current = f"{overlap_text} {piece}".strip()
                else:
                    current = piece
            else:
                current = piece

    if current:
        chunks.append(current)
    return chunks


def _sliding_window(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    step = max(1, chunk_size - chunk_overlap)
    chunks: list[str] = []
    start = 0
    total = len(text)
    while start < total:
        end = min(total, start + chunk_size)
        snippet = text[start:end].strip()
        if snippet:
            chunks.append(snippet)
        if end >= total:
            break
        start += step
    return chunks


def _sections_from_blocks(doc: DocumentResult) -> list[tuple[str | None, int, list[tuple[str, bool]]]]:
    """Group DocumentBlocks into sections: (heading, page, [(text, is_table), ...])."""
    sections: list[tuple[str | None, int, list[tuple[str, bool]]]] = []
    current_heading: str | None = None
    current_page: int = 1
    current_items: list[tuple[str, bool]] = []

    def flush() -> None:
        nonlocal current_items
        if current_items:
            sections.append((current_heading, current_page, current_items))
            current_items = []

    for block in doc.blocks:
        if block.type == BlockType.PAGE_BREAK:
            current_page = block.page
            continue

        text = (block.text or "").strip()
        if not text:
            continue

        if block.type in (BlockType.TITLE, BlockType.HEADING):
            flush()
            current_heading = text.lstrip("#").strip() or None
            current_page = block.page or current_page
            current_items.append((text, False))
        elif block.type == BlockType.TABLE:
            current_items.append((text, True))
            if current_page == 1 and block.page:
                current_page = block.page
        else:
            if not current_items and block.page:
                current_page = block.page
            current_items.append((text, False))

    flush()
    return sections


def _sections_from_markdown(text: str) -> list[tuple[str | None, int, list[tuple[str, bool]]]]:
    """Fallback section parser from Markdown headings and tables."""
    lines = text.splitlines()
    sections: list[tuple[str | None, int, list[tuple[str, bool]]]] = []
    current_heading: str | None = None
    current_items: list[tuple[str, bool]] = []
    buf: list[str] = []
    in_table = False

    def flush_buf() -> None:
        nonlocal buf, in_table
        if buf:
            content = "\n".join(buf).strip()
            if content:
                current_items.append((content, in_table))
            buf = []
        in_table = False

    def flush_section() -> None:
        nonlocal current_items
        flush_buf()
        if current_items:
            sections.append((current_heading, 1, current_items))
            current_items = []

    for line in lines:
        heading_match = _HEADING_RE.match(line.strip())
        if heading_match:
            flush_section()
            current_heading = heading_match.group(2).strip() or None
            buf.append(line.strip())
            flush_buf()
            continue

        is_table_line = bool(_TABLE_LINE_RE.match(line))
        if not line.strip():
            flush_buf()
            continue

        if is_table_line and not in_table:
            flush_buf()
            in_table = True
            buf.append(line)
        elif not is_table_line and in_table:
            flush_buf()
            buf.append(line)
        else:
            buf.append(line)

    flush_section()
    return sections


def _chunk_semantic(
    doc: DocumentResult,
    chunk_size: int,
    chunk_overlap: int,
) -> list[ChunkResult]:
    sections = (
        _sections_from_blocks(doc)
        if doc.blocks
        else _sections_from_markdown(doc.markdown or doc.plain_text)
    )
    if not sections:
        source = (doc.markdown or doc.plain_text or "").strip()
        if not source:
            return []
        return [
            _make_chunk(doc.doc_id, idx, piece, strategy="semantic")
            for idx, piece in enumerate(_split_recursive(source, chunk_size, chunk_overlap))
        ]

    # Allow short tables to stay intact up to 1.5x chunk_size (at least 900 chars)
    table_keep_limit = max(int(chunk_size * 1.5), 900)
    results: list[ChunkResult] = []
    idx = 0

    for heading, page, items in sections:
        current_parts: list[str] = []
        current_len = 0

        def flush_current() -> None:
            nonlocal idx, current_parts, current_len
            if not current_parts:
                return
            combined = "\n\n".join(current_parts).strip()
            if combined:
                results.append(
                    _make_chunk(
                        doc.doc_id,
                        idx,
                        combined,
                        strategy="semantic",
                        heading=heading,
                        page=page,
                    )
                )
                idx += 1
            current_parts = []
            current_len = 0

        for item_text, is_table in items:
            item_len = len(item_text)
            if is_table and item_len <= table_keep_limit:
                if current_parts and current_len + 2 + item_len > chunk_size:
                    flush_current()
                current_parts.append(item_text)
                current_len += item_len + (2 if len(current_parts) > 1 else 0)
                if current_len >= chunk_size:
                    flush_current()
                continue

            if item_len <= chunk_size:
                if current_parts and current_len + 2 + item_len > chunk_size:
                    overlap_tail = ""
                    if chunk_overlap > 0:
                        joined = "\n\n".join(current_parts)
                        overlap_tail = joined[-chunk_overlap:].lstrip()
                        sp = overlap_tail.find(" ")
                        if 0 < sp < len(overlap_tail) // 2:
                            overlap_tail = overlap_tail[sp + 1 :]
                    flush_current()
                    if overlap_tail and len(overlap_tail) + 2 + item_len <= chunk_size:
                        current_parts.append(overlap_tail)
                        current_len = len(overlap_tail)
                current_parts.append(item_text)
                current_len += item_len + (2 if len(current_parts) > 1 else 0)
            else:
                flush_current()
                sub_chunks = _split_recursive(item_text, chunk_size, chunk_overlap)
                for sub in sub_chunks:
                    results.append(
                        _make_chunk(
                            doc.doc_id,
                            idx,
                            sub,
                            strategy="semantic",
                            heading=heading,
                            page=page,
                        )
                    )
                    idx += 1

        flush_current()

    return results


def chunk_document(
    doc: DocumentResult,
    chunk_size: int = 500,
    chunk_overlap: int = 80,
    strategy: str = "semantic",
) -> list[ChunkResult]:
    """Split a DocumentResult into RAG-ready chunks using the chosen strategy."""
    size = max(50, int(chunk_size))
    overlap = min(max(0, int(chunk_overlap)), size - 1)
    strat = (strategy or "semantic").strip().lower()

    source = (doc.markdown or doc.plain_text or "").strip()
    if not source and not doc.blocks:
        return []

    if strat == "sliding":
        pieces = _sliding_window(source, size, overlap)
        return [
            _make_chunk(doc.doc_id, idx, piece, strategy="sliding")
            for idx, piece in enumerate(pieces)
        ]

    if strat == "recursive":
        pieces = _split_recursive(source, size, overlap)
        return [
            _make_chunk(doc.doc_id, idx, piece, strategy="recursive")
            for idx, piece in enumerate(pieces)
        ]

    return _chunk_semantic(doc, size, overlap)
