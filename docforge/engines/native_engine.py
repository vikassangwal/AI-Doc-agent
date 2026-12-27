"""Built-in zero-heavy-dependency document processing engine for DocForge AI."""

from __future__ import annotations

import csv
import io
import json
import mimetypes
import re
import time
import uuid
from pathlib import Path
from typing import Any

from docforge.core.base_engine import BaseEngine
from docforge.core.schema import (
    BlockType,
    DocumentBlock,
    DocumentMetadata,
    DocumentResult,
    FormulaData,
    ProcessingOptions,
    TableData,
)

# Unicode ranges for lightweight script/language detection
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_CJK_RE = re.compile(r"[\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF]")
_LATIN_RE = re.compile(r"[A-Za-z]")

# Math / LaTeX pattern matchers
_DISPLAY_MATH_RE = re.compile(r"\$\$(.+?)\$\$|\\\[(.+?)\\\]", re.DOTALL)
_INLINE_MATH_PAREN_RE = re.compile(r"\\\((.+?)\\\)")
# Avoid matching currency like $100 or $12.50 by requiring a letter, backslash, or math operator
_INLINE_MATH_DOLLAR_RE = re.compile(
    r"(?<!\$)\$(?!\$)(?!\d+(?:[.,]\d+)?\s*(?:$|[.,;:!?)\]\s]))([^$\n]{1,120}?)(?<!\\)\$(?!\$)"
)
_LATEX_CMD_RE = re.compile(r"\\[a-zA-Z]{2,}")

# Markdown patterns
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_MD_FENCE_RE = re.compile(r"^\s*```([\w+-]*)\s*$")
_MD_LIST_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+(.+)$")
_MD_QUOTE_RE = re.compile(r"^\s*>\s?(.*)$")
_MD_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?\s*$")

# Plain text / PDF heuristic patterns
_NUMBERED_HEADING_RE = re.compile(r"^(\d+(?:\.\d+){0,3})[.)]?\s+([A-Z\u0900-\u097F][^\n]{1,80})$")
_SECTION_KEYWORD_RE = re.compile(
    r"^(?:chapter|section|appendix|abstract|introduction|conclusion|references|summary|overview|executive summary|table of contents)\b",
    re.IGNORECASE,
)
_KV_RE = re.compile(r"^([A-Za-z\u0900-\u097F][A-Za-z0-9\u0900-\u097F _/\-.#]{1,40})\s*:\s+(.{1,240})$")
_WHITESPACE_COL_SPLIT_RE = re.compile(r"\s{2,}|\t+")


def detect_languages(text: str, hint: str = "auto") -> tuple[str, list[str]]:
    """Detect scripts/languages present using lightweight Unicode range counts."""
    if not text:
        return (hint if hint and hint != "auto" else "en", ["en"])

    devanagari = len(_DEVANAGARI_RE.findall(text))
    cjk = len(_CJK_RE.findall(text))
    latin = len(_LATIN_RE.findall(text))
    total = devanagari + cjk + latin

    if total == 0:
        primary = hint if hint and hint != "auto" else "en"
        return primary, [primary]

    detected: list[tuple[str, int]] = []
    if devanagari > 0 and (devanagari >= 3 or devanagari / total >= 0.05):
        detected.append(("hi", devanagari))
    if latin > 0 and (latin >= 5 or latin / total >= 0.05):
        detected.append(("en", latin))
    if cjk > 0 and (cjk >= 3 or cjk / total >= 0.05):
        detected.append(("cjk", cjk))

    if not detected:
        primary = hint if hint and hint != "auto" else "en"
        return primary, [primary]

    detected.sort(key=lambda item: item[1], reverse=True)
    langs = [code for code, _ in detected]

    if hint and hint != "auto":
        return hint, langs
    if len(langs) > 1 and detected[1][1] / total >= 0.15:
        return "multilingual", langs
    return langs[0], langs


def _read_text_with_fallback(file_path: Path) -> tuple[str, list[str]]:
    warnings: list[str] = []
    raw = file_path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "utf-16", "latin-1"):
        try:
            text = raw.decode(enc)
            if enc == "latin-1":
                warnings.append("File decoded with latin-1 fallback; some characters may differ.")
            return text, warnings
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace"), ["File decoded with replacement characters."]


def _is_probable_math(expr: str) -> bool:
    expr = expr.strip()
    if not expr:
        return False
    if _LATEX_CMD_RE.search(expr):
        return True
    if any(sym in expr for sym in ("=", "^", "_", "±", "∑", "∫", "√", "≤", "≥", "≠", "≈")):
        return True
    return False


def _extract_formulas(
    text: str,
    page: int,
    counter: list[int],
    seen: set[str],
) -> list[FormulaData]:
    found: list[FormulaData] = []
    for match in _DISPLAY_MATH_RE.finditer(text):
        latex = (match.group(1) or match.group(2) or "").strip()
        if latex and latex not in seen:
            seen.add(latex)
            counter[0] += 1
            found.append(
                FormulaData(
                    formula_id=f"f{counter[0]}",
                    page=page,
                    latex=latex,
                    raw_text=match.group(0),
                )
            )
    for match in _INLINE_MATH_PAREN_RE.finditer(text):
        latex = (match.group(1) or "").strip()
        if latex and latex not in seen:
            seen.add(latex)
            counter[0] += 1
            found.append(
                FormulaData(
                    formula_id=f"f{counter[0]}",
                    page=page,
                    latex=latex,
                    raw_text=match.group(0),
                )
            )
    for match in _INLINE_MATH_DOLLAR_RE.finditer(text):
        latex = (match.group(1) or "").strip()
        if latex and _is_probable_math(latex) and latex not in seen:
            seen.add(latex)
            counter[0] += 1
            found.append(
                FormulaData(
                    formula_id=f"f{counter[0]}",
                    page=page,
                    latex=latex,
                    raw_text=match.group(0),
                )
            )
    return found


def _split_pipe_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _guess_heading_level(line: str) -> int | None:
    s = line.strip()
    if not s or len(s) > 100 or s.endswith((".", ",", ";", "?")):
        return None
    if s.startswith(("http://", "https://", "-", "*", "•")):
        return None

    m_num = _NUMBERED_HEADING_RE.match(s)
    if m_num:
        depth = m_num.group(1).count(".") + 1
        return min(depth + 1, 6)

    if _SECTION_KEYWORD_RE.match(s) and len(s.split()) <= 6:
        return 2

    letters = [ch for ch in s if ch.isalpha()]
    if len(letters) >= 3 and all(ch.isupper() for ch in letters) and len(s.split()) <= 10:
        return 2

    return None


def _build_markdown_from_blocks(blocks: list[DocumentBlock], tables_by_id: dict[str, TableData]) -> str:
    parts: list[str] = []
    for block in blocks:
        if block.type == BlockType.PAGE_BREAK:
            parts.append(f"\n---\n<!-- Page {block.page} -->\n")
        elif block.type == BlockType.TITLE:
            parts.append(f"# {block.text.strip()}")
        elif block.type == BlockType.HEADING:
            lvl = max(1, min(block.level or 2, 6))
            parts.append(f"{'#' * lvl} {block.text.strip()}")
        elif block.type == BlockType.LIST_ITEM:
            parts.append(f"- {block.text.strip()}")
        elif block.type == BlockType.QUOTE:
            quoted = "\n".join(f"> {ln}" for ln in block.text.splitlines())
            parts.append(quoted)
        elif block.type == BlockType.CODE:
            lang = block.metadata.get("language", "")
            parts.append(f"```{lang}\n{block.text.rstrip()}\n```")
        elif block.type == BlockType.FORMULA:
            raw = block.text.strip()
            if raw.startswith("$$") or raw.startswith("\\["):
                parts.append(raw)
            else:
                parts.append(f"$$\n{raw}\n$$")
        elif block.type == BlockType.TABLE:
            tid = block.metadata.get("table_id")
            if tid and tid in tables_by_id:
                t = tables_by_id[tid]
                md_table = t.to_markdown()
                if t.caption:
                    parts.append(f"**{t.caption}**\n\n{md_table}" if md_table else f"**{t.caption}**")
                elif md_table:
                    parts.append(md_table)
            elif block.text.strip():
                parts.append(block.text.strip())
        elif block.type == BlockType.KEY_VALUE:
            parts.append(f"**{block.metadata.get('key', '')}:** {block.metadata.get('value', block.text)}")
        else:
            if block.text.strip():
                parts.append(block.text.strip())
    return "\n\n".join(p for p in parts if p.strip()).strip()


def _table_rows_to_data(
    rows: list[list[Any]],
    table_id: str,
    page: int = 1,
    caption: str | None = None,
) -> TableData | None:
    cleaned: list[list[str]] = []
    for row in rows:
        str_row = ["" if cell is None else str(cell).strip() for cell in row]
        if any(str_row):
            cleaned.append(str_row)
    if not cleaned:
        return None
    max_cols = max(len(r) for r in cleaned)
    normalized = [r + [""] * (max_cols - len(r)) for r in cleaned]
    headers = normalized[0]
    body = normalized[1:] if len(normalized) > 1 else []
    return TableData(
        table_id=table_id,
        page=page,
        caption=caption,
        headers=headers,
        rows=body,
    )


class NativeEngine(BaseEngine):
    """Built-in lightweight parser that works with zero heavy ML dependencies."""

    engine_id = "native"
    name = "DocForge Native Parser"
    repo = "docforge-ai/native"
    repo_url = "https://github.com/docforge-ai/docforge-ai"
    license = "MIT"
    license_note = "Built-in permissive parser (pypdf, python-docx, openpyxl, beautifulsoup4)."
    description = (
        "Fast, zero-GPU built-in parser for PDF, DOCX, XLSX, CSV, TSV, HTML, "
        "Markdown, JSON, XML, YAML, and plain text documents."
    )
    strengths = [
        "Always available (no heavy ML dependencies)",
        "Fast CPU-only processing",
        "Native Office, CSV, HTML, Markdown, and JSON support",
        "Built-in Devanagari/Latin/CJK script detection",
    ]
    supported_formats = [
        "pdf",
        "docx",
        "xlsx",
        "xlsm",
        "csv",
        "tsv",
        "html",
        "htm",
        "md",
        "markdown",
        "json",
        "txt",
        "log",
        "xml",
        "yaml",
        "yml",
    ]
    install_command = "Built-in (always installed)"
    priority = 30
    requires_gpu = False

    def is_available(self) -> bool:
        return True

    def parse(
        self,
        file_path: Path,
        options: ProcessingOptions,
        original_filename: str | None = None,
    ) -> DocumentResult:
        t0 = time.perf_counter()
        path = Path(file_path)
        display_name = original_filename or path.name
        ext = Path(display_name).suffix.lower().lstrip(".") or path.suffix.lower().lstrip(".")
        size_bytes = path.stat().st_size if path.exists() else 0
        mime_type = mimetypes.guess_type(display_name)[0] or "application/octet-stream"

        blocks: list[DocumentBlock] = []
        tables: list[TableData] = []
        formulas: list[FormulaData] = []
        warnings: list[str] = []
        page_count = 1

        try:
            if ext == "pdf":
                blocks, tables, formulas, page_count, warnings = self._parse_pdf(path, options)
            elif ext == "docx":
                blocks, tables, formulas, page_count, warnings = self._parse_docx(path, options)
            elif ext in {"xlsx", "xlsm"}:
                blocks, tables, page_count, warnings = self._parse_xlsx(path, options)
            elif ext in {"csv", "tsv"}:
                blocks, tables, warnings = self._parse_csv(path, delimiter="\t" if ext == "tsv" else ",", options=options)
            elif ext in {"html", "htm"}:
                blocks, tables, formulas, warnings = self._parse_html(path, options)
            elif ext in {"md", "markdown"}:
                blocks, tables, formulas, warnings = self._parse_markdown(path, options)
            elif ext == "json":
                blocks, tables, warnings = self._parse_json(path, options)
            else:
                # txt, log, xml, yaml, yml, or unknown text format
                blocks, tables, formulas, warnings = self._parse_text_smart(path, options, ext=ext)
        except Exception as exc:
            warnings.append(f"Primary native parser for .{ext} failed ({exc}); fell back to raw text reader.")
            try:
                raw_text, enc_warnings = _read_text_with_fallback(path)
                warnings.extend(enc_warnings)
                blocks = [
                    DocumentBlock(
                        block_id="b1",
                        type=BlockType.PARAGRAPH,
                        text=raw_text.strip(),
                        page=1,
                    )
                ] if raw_text.strip() else []
            except Exception as inner_exc:
                warnings.append(f"Raw text fallback also failed: {inner_exc}")

        tables_by_id = {t.table_id: t for t in tables}
        markdown = _build_markdown_from_blocks(blocks, tables_by_id)
        plain_text = self._blocks_to_plain_text(blocks, tables_by_id)

        char_count = len(plain_text)
        word_count = len(plain_text.split())
        primary_lang, detected_langs = detect_languages(plain_text, hint=options.language)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        metadata = DocumentMetadata(
            filename=display_name,
            extension=ext,
            mime_type=mime_type,
            size_bytes=size_bytes,
            page_count=max(1, page_count),
            word_count=word_count,
            char_count=char_count,
            language=primary_lang,
            detected_languages=detected_langs,
            engine_used=self.engine_id,
            engine_reason="Built-in native parser selected.",
            processing_time_ms=elapsed_ms,
            extra={
                "block_count": len(blocks),
                "table_count": len(tables),
                "formula_count": len(formulas),
            },
        )

        return DocumentResult(
            doc_id=uuid.uuid4().hex[:12],
            metadata=metadata,
            markdown=markdown,
            plain_text=plain_text,
            blocks=blocks,
            tables=tables,
            formulas=formulas,
            warnings=warnings,
        )

    def _blocks_to_plain_text(
        self,
        blocks: list[DocumentBlock],
        tables_by_id: dict[str, TableData],
    ) -> str:
        lines: list[str] = []
        for block in blocks:
            if block.type == BlockType.PAGE_BREAK:
                continue
            if block.type == BlockType.TABLE:
                tid = block.metadata.get("table_id")
                if tid and tid in tables_by_id:
                    t = tables_by_id[tid]
                    if t.caption:
                        lines.append(t.caption)
                    if t.headers:
                        lines.append(" | ".join(t.headers))
                    for row in t.rows:
                        lines.append(" | ".join(row))
                    continue
            if block.text.strip():
                lines.append(block.text.strip())
        return "\n\n".join(lines).strip()

    # ------------------------------------------------------------------
    # PDF
    # ------------------------------------------------------------------
    def _parse_pdf(
        self,
        file_path: Path,
        options: ProcessingOptions,
    ) -> tuple[list[DocumentBlock], list[TableData], list[FormulaData], int, list[str]]:
        from pypdf import PdfReader

        reader = PdfReader(str(file_path))
        warnings: list[str] = []
        blocks: list[DocumentBlock] = []
        tables: list[TableData] = []
        formulas: list[FormulaData] = []
        block_idx = 0
        table_idx = 0
        formula_counter = [0]
        seen_formulas: set[str] = set()

        num_pages = len(reader.pages)
        if num_pages == 0:
            warnings.append("PDF contains 0 pages.")
            return blocks, tables, formulas, 1, warnings

        total_chars = 0
        for page_num, page in enumerate(reader.pages, start=1):
            if page_num > 1:
                block_idx += 1
                blocks.append(
                    DocumentBlock(
                        block_id=f"b{block_idx}",
                        type=BlockType.PAGE_BREAK,
                        text=f"Page {page_num}",
                        page=page_num,
                    )
                )
            try:
                text = page.extract_text() or ""
            except Exception as exc:
                warnings.append(f"Failed to extract text on page {page_num}: {exc}")
                text = ""
            total_chars += len(text.strip())
            if not text.strip():
                continue

            page_blocks, page_tables, page_formulas, block_idx, table_idx = self._parse_lines_to_structure(
                lines=text.splitlines(),
                page=page_num,
                options=options,
                block_idx=block_idx,
                table_idx=table_idx,
                formula_counter=formula_counter,
                seen_formulas=seen_formulas,
            )
            blocks.extend(page_blocks)
            tables.extend(page_tables)
            formulas.extend(page_formulas)

        if total_chars == 0:
            warnings.append(
                "No selectable text found in PDF. This may be a scanned document; "
                "install PaddleOCR or Docling for OCR support."
            )

        return blocks, tables, formulas, max(1, num_pages), warnings

    # ------------------------------------------------------------------
    # DOCX
    # ------------------------------------------------------------------
    def _parse_docx(
        self,
        file_path: Path,
        options: ProcessingOptions,
    ) -> tuple[list[DocumentBlock], list[TableData], list[FormulaData], int, list[str]]:
        from docx import Document as DocxDocument
        from docx.oxml.ns import qn

        doc = DocxDocument(str(file_path))
        blocks: list[DocumentBlock] = []
        tables: list[TableData] = []
        formulas: list[FormulaData] = []
        warnings: list[str] = []
        block_idx = 0
        table_idx = 0
        formula_counter = [0]
        seen_formulas: set[str] = set()

        # Walk body children in document order to preserve paragraph/table interleaving
        para_map = {p._element: p for p in doc.paragraphs}
        table_map = {t._element: t for t in doc.tables}
        body = doc.element.body

        for child in body:
            if child in para_map:
                p = para_map[child]
                text = p.text.strip()
                if not text:
                    continue
                style_name = (p.style.name if p.style and p.style.name else "").lower()
                block_idx += 1
                if style_name == "title":
                    blocks.append(
                        DocumentBlock(block_id=f"b{block_idx}", type=BlockType.TITLE, text=text, level=1, page=1)
                    )
                elif style_name.startswith("heading"):
                    digits = "".join(ch for ch in style_name if ch.isdigit())
                    level = int(digits) if digits else 2
                    blocks.append(
                        DocumentBlock(
                            block_id=f"b{block_idx}",
                            type=BlockType.HEADING,
                            text=text,
                            level=max(1, min(level, 6)),
                            page=1,
                        )
                    )
                elif "list" in style_name:
                    blocks.append(
                        DocumentBlock(block_id=f"b{block_idx}", type=BlockType.LIST_ITEM, text=text, page=1)
                    )
                elif "quote" in style_name:
                    blocks.append(
                        DocumentBlock(block_id=f"b{block_idx}", type=BlockType.QUOTE, text=text, page=1)
                    )
                else:
                    blocks.append(
                        DocumentBlock(block_id=f"b{block_idx}", type=BlockType.PARAGRAPH, text=text, page=1)
                    )
                if options.extract_formulas:
                    formulas.extend(_extract_formulas(text, page=1, counter=formula_counter, seen=seen_formulas))
            elif child in table_map and options.extract_tables:
                t = table_map[child]
                rows = [[cell.text.strip() for cell in row.cells] for row in t.rows]
                table_idx += 1
                tid = f"t{table_idx}"
                tdata = _table_rows_to_data(rows, table_id=tid, page=1)
                if tdata:
                    tables.append(tdata)
                    block_idx += 1
                    blocks.append(
                        DocumentBlock(
                            block_id=f"b{block_idx}",
                            type=BlockType.TABLE,
                            text=tdata.to_markdown(),
                            page=1,
                            metadata={"table_id": tid},
                        )
                    )
            elif child.tag == qn("w:p"):
                continue

        # Rough page estimate based on paragraph count if no explicit breaks exist
        approx_pages = max(1, (len(blocks) // 35) + 1)
        return blocks, tables, formulas, approx_pages, warnings

    # ------------------------------------------------------------------
    # XLSX / XLSM
    # ------------------------------------------------------------------
    def _parse_xlsx(
        self,
        file_path: Path,
        options: ProcessingOptions,
    ) -> tuple[list[DocumentBlock], list[TableData], int, list[str]]:
        import openpyxl

        wb = openpyxl.load_workbook(str(file_path), data_only=True, read_only=True)
        blocks: list[DocumentBlock] = []
        tables: list[TableData] = []
        warnings: list[str] = []
        block_idx = 0
        table_idx = 0

        try:
            sheet_names = list(wb.sheetnames)
            for page_num, sheet_name in enumerate(sheet_names, start=1):
                ws = wb[sheet_name]
                rows: list[list[Any]] = []
                for row in ws.iter_rows(values_only=True):
                    rows.append(list(row))

                block_idx += 1
                blocks.append(
                    DocumentBlock(
                        block_id=f"b{block_idx}",
                        type=BlockType.HEADING,
                        text=f"Sheet: {sheet_name}",
                        level=2,
                        page=page_num,
                    )
                )

                if options.extract_tables:
                    table_idx += 1
                    tid = f"t{table_idx}"
                    tdata = _table_rows_to_data(rows, table_id=tid, page=page_num, caption=sheet_name)
                    if tdata:
                        tables.append(tdata)
                        block_idx += 1
                        blocks.append(
                            DocumentBlock(
                                block_id=f"b{block_idx}",
                                type=BlockType.TABLE,
                                text=tdata.to_markdown(),
                                page=page_num,
                                metadata={"table_id": tid, "sheet_name": sheet_name},
                            )
                        )
                    else:
                        warnings.append(f"Sheet '{sheet_name}' is empty.")
                else:
                    raw = "\n".join(
                        " | ".join("" if c is None else str(c).strip() for c in r)
                        for r in rows
                        if any(c is not None and str(c).strip() for c in r)
                    )
                    if raw:
                        block_idx += 1
                        blocks.append(
                            DocumentBlock(
                                block_id=f"b{block_idx}",
                                type=BlockType.PARAGRAPH,
                                text=raw,
                                page=page_num,
                            )
                        )
        finally:
            wb.close()

        return blocks, tables, max(1, len(sheet_names)), warnings

    # ------------------------------------------------------------------
    # CSV / TSV
    # ------------------------------------------------------------------
    def _parse_csv(
        self,
        file_path: Path,
        delimiter: str,
        options: ProcessingOptions,
    ) -> tuple[list[DocumentBlock], list[TableData], list[str]]:
        text, warnings = _read_text_with_fallback(file_path)
        reader = csv.reader(io.StringIO(text), delimiter=delimiter)
        rows = [row for row in reader]

        blocks: list[DocumentBlock] = []
        tables: list[TableData] = []
        tdata = _table_rows_to_data(rows, table_id="t1", page=1, caption=file_path.name)
        if tdata:
            if options.extract_tables:
                tables.append(tdata)
                blocks.append(
                    DocumentBlock(
                        block_id="b1",
                        type=BlockType.TABLE,
                        text=tdata.to_markdown(),
                        page=1,
                        metadata={"table_id": "t1"},
                    )
                )
            else:
                blocks.append(
                    DocumentBlock(
                        block_id="b1",
                        type=BlockType.PARAGRAPH,
                        text=tdata.to_markdown(),
                        page=1,
                    )
                )
        return blocks, tables, warnings

    # ------------------------------------------------------------------
    # HTML / HTM
    # ------------------------------------------------------------------
    def _parse_html(
        self,
        file_path: Path,
        options: ProcessingOptions,
    ) -> tuple[list[DocumentBlock], list[TableData], list[FormulaData], list[str]]:
        from bs4 import BeautifulSoup, Tag

        html_text, warnings = _read_text_with_fallback(file_path)
        soup = BeautifulSoup(html_text, "html.parser")
        for tag in soup(["script", "style", "noscript", "svg"]):
            tag.decompose()

        blocks: list[DocumentBlock] = []
        tables: list[TableData] = []
        formulas: list[FormulaData] = []
        block_idx = 0
        table_idx = 0
        formula_counter = [0]
        seen_formulas: set[str] = set()

        root = soup.body if soup.body else soup
        target_tags = {
            "h1", "h2", "h3", "h4", "h5", "h6",
            "p", "li", "pre", "blockquote", "table",
        }

        def walk(node: Tag) -> None:
            nonlocal block_idx, table_idx
            for child in node.children:
                if not isinstance(child, Tag):
                    continue
                name = child.name.lower()
                if name in target_tags:
                    if name == "table" and options.extract_tables:
                        caption_tag = child.find("caption")
                        caption = caption_tag.get_text(" ", strip=True) if caption_tag else None
                        rows: list[list[str]] = []
                        for tr in child.find_all("tr"):
                            cells = tr.find_all(["th", "td"])
                            if cells:
                                rows.append([c.get_text(" ", strip=True) for c in cells])
                        table_idx += 1
                        tid = f"t{table_idx}"
                        tdata = _table_rows_to_data(rows, table_id=tid, page=1, caption=caption)
                        if tdata:
                            tables.append(tdata)
                            block_idx += 1
                            blocks.append(
                                DocumentBlock(
                                    block_id=f"b{block_idx}",
                                    type=BlockType.TABLE,
                                    text=tdata.to_markdown(),
                                    page=1,
                                    metadata={"table_id": tid},
                                )
                            )
                        continue

                    text = child.get_text("\n" if name == "pre" else " ", strip=True)
                    if not text:
                        continue
                    block_idx += 1
                    if name in {"h1", "h2", "h3", "h4", "h5", "h6"}:
                        lvl = int(name[1])
                        btype = BlockType.TITLE if lvl == 1 and block_idx == 1 else BlockType.HEADING
                        blocks.append(
                            DocumentBlock(block_id=f"b{block_idx}", type=btype, text=text, level=lvl, page=1)
                        )
                    elif name == "li":
                        blocks.append(
                            DocumentBlock(block_id=f"b{block_idx}", type=BlockType.LIST_ITEM, text=text, page=1)
                        )
                    elif name == "pre":
                        blocks.append(
                            DocumentBlock(block_id=f"b{block_idx}", type=BlockType.CODE, text=text, page=1)
                        )
                    elif name == "blockquote":
                        blocks.append(
                            DocumentBlock(block_id=f"b{block_idx}", type=BlockType.QUOTE, text=text, page=1)
                        )
                    else:
                        blocks.append(
                            DocumentBlock(block_id=f"b{block_idx}", type=BlockType.PARAGRAPH, text=text, page=1)
                        )
                    if options.extract_formulas and name != "pre":
                        formulas.extend(
                            _extract_formulas(text, page=1, counter=formula_counter, seen=seen_formulas)
                        )
                else:
                    walk(child)

        walk(root)
        if not blocks:
            fallback = root.get_text("\n", strip=True)
            if fallback:
                blocks.append(DocumentBlock(block_id="b1", type=BlockType.PARAGRAPH, text=fallback, page=1))

        return blocks, tables, formulas, warnings

    # ------------------------------------------------------------------
    # Markdown
    # ------------------------------------------------------------------
    def _parse_markdown(
        self,
        file_path: Path,
        options: ProcessingOptions,
    ) -> tuple[list[DocumentBlock], list[TableData], list[FormulaData], list[str]]:
        text, warnings = _read_text_with_fallback(file_path)
        lines = text.splitlines()
        blocks: list[DocumentBlock] = []
        tables: list[TableData] = []
        formulas: list[FormulaData] = []
        block_idx = 0
        table_idx = 0
        formula_counter = [0]
        seen_formulas: set[str] = set()

        i = 0
        n = len(lines)
        while i < n:
            line = lines[i]
            stripped = line.strip()

            if not stripped:
                i += 1
                continue

            # Fenced code block
            m_fence = _MD_FENCE_RE.match(line)
            if m_fence:
                lang = m_fence.group(1) or ""
                code_lines: list[str] = []
                i += 1
                while i < n and not _MD_FENCE_RE.match(lines[i]):
                    code_lines.append(lines[i])
                    i += 1
                i += 1  # consume closing fence
                block_idx += 1
                blocks.append(
                    DocumentBlock(
                        block_id=f"b{block_idx}",
                        type=BlockType.CODE,
                        text="\n".join(code_lines),
                        page=1,
                        metadata={"language": lang},
                    )
                )
                continue

            # Display math block $$...$$
            if stripped.startswith("$$"):
                if stripped.endswith("$$") and len(stripped) > 4:
                    latex = stripped[2:-2].strip()
                    raw = stripped
                    i += 1
                else:
                    math_lines = [stripped[2:]] if len(stripped) > 2 else []
                    i += 1
                    while i < n and "$$" not in lines[i]:
                        math_lines.append(lines[i])
                        i += 1
                    if i < n:
                        tail = lines[i].split("$$", 1)[0]
                        if tail.strip():
                            math_lines.append(tail)
                        i += 1
                    latex = "\n".join(math_lines).strip()
                    raw = f"$$\n{latex}\n$$"
                if latex:
                    block_idx += 1
                    blocks.append(
                        DocumentBlock(block_id=f"b{block_idx}", type=BlockType.FORMULA, text=raw, page=1)
                    )
                    if options.extract_formulas and latex not in seen_formulas:
                        seen_formulas.add(latex)
                        formula_counter[0] += 1
                        formulas.append(
                            FormulaData(formula_id=f"f{formula_counter[0]}", page=1, latex=latex, raw_text=raw)
                        )
                continue

            # Pipe table
            if "|" in line and i + 1 < n and _MD_TABLE_SEP_RE.match(lines[i + 1]):
                header_cells = _split_pipe_row(line)
                table_rows = [header_cells]
                i += 2  # skip header + separator
                while i < n and "|" in lines[i] and lines[i].strip():
                    table_rows.append(_split_pipe_row(lines[i]))
                    i += 1
                if options.extract_tables:
                    table_idx += 1
                    tid = f"t{table_idx}"
                    tdata = _table_rows_to_data(table_rows, table_id=tid, page=1)
                    if tdata:
                        tables.append(tdata)
                        block_idx += 1
                        blocks.append(
                            DocumentBlock(
                                block_id=f"b{block_idx}",
                                type=BlockType.TABLE,
                                text=tdata.to_markdown(),
                                page=1,
                                metadata={"table_id": tid},
                            )
                        )
                else:
                    block_idx += 1
                    blocks.append(
                        DocumentBlock(
                            block_id=f"b{block_idx}",
                            type=BlockType.PARAGRAPH,
                            text="\n".join(" | ".join(r) for r in table_rows),
                            page=1,
                        )
                    )
                continue

            # Heading
            m_head = _MD_HEADING_RE.match(line)
            if m_head:
                lvl = len(m_head.group(1))
                title = m_head.group(2).strip()
                block_idx += 1
                btype = BlockType.TITLE if lvl == 1 and block_idx == 1 else BlockType.HEADING
                blocks.append(
                    DocumentBlock(block_id=f"b{block_idx}", type=btype, text=title, level=lvl, page=1)
                )
                i += 1
                continue

            # Blockquote
            m_quote = _MD_QUOTE_RE.match(line)
            if m_quote:
                q_lines = [m_quote.group(1)]
                i += 1
                while i < n:
                    mq = _MD_QUOTE_RE.match(lines[i])
                    if mq:
                        q_lines.append(mq.group(1))
                        i += 1
                    else:
                        break
                q_text = "\n".join(q_lines).strip()
                block_idx += 1
                blocks.append(DocumentBlock(block_id=f"b{block_idx}", type=BlockType.QUOTE, text=q_text, page=1))
                continue

            # List item
            m_list = _MD_LIST_RE.match(line)
            if m_list:
                item_text = m_list.group(1).strip()
                block_idx += 1
                blocks.append(
                    DocumentBlock(block_id=f"b{block_idx}", type=BlockType.LIST_ITEM, text=item_text, page=1)
                )
                if options.extract_formulas:
                    formulas.extend(
                        _extract_formulas(item_text, page=1, counter=formula_counter, seen=seen_formulas)
                    )
                i += 1
                continue

            # Paragraph (coalesce consecutive plain lines)
            para_lines = [stripped]
            i += 1
            while i < n:
                nxt = lines[i]
                nxt_s = nxt.strip()
                if (
                    not nxt_s
                    or _MD_HEADING_RE.match(nxt)
                    or _MD_FENCE_RE.match(nxt)
                    or _MD_LIST_RE.match(nxt)
                    or _MD_QUOTE_RE.match(nxt)
                    or nxt_s.startswith("$$")
                    or ("|" in nxt and i + 1 < n and _MD_TABLE_SEP_RE.match(lines[i + 1]))
                ):
                    break
                para_lines.append(nxt_s)
                i += 1
            para_text = " ".join(para_lines).strip()
            block_idx += 1
            blocks.append(
                DocumentBlock(block_id=f"b{block_idx}", type=BlockType.PARAGRAPH, text=para_text, page=1)
            )
            if options.extract_formulas:
                formulas.extend(
                    _extract_formulas(para_text, page=1, counter=formula_counter, seen=seen_formulas)
                )

        return blocks, tables, formulas, warnings

    # ------------------------------------------------------------------
    # JSON
    # ------------------------------------------------------------------
    def _parse_json(
        self,
        file_path: Path,
        options: ProcessingOptions,
    ) -> tuple[list[DocumentBlock], list[TableData], list[str]]:
        text, warnings = _read_text_with_fallback(file_path)
        blocks: list[DocumentBlock] = []
        tables: list[TableData] = []
        data = json.loads(text)
        block_idx = 0
        table_idx = 0

        if isinstance(data, dict):
            block_idx += 1
            blocks.append(
                DocumentBlock(block_id=f"b{block_idx}", type=BlockType.HEADING, text="JSON Summary", level=2, page=1)
            )
            for k, v in data.items():
                if isinstance(v, (str, int, float, bool)) or v is None:
                    block_idx += 1
                    blocks.append(
                        DocumentBlock(
                            block_id=f"b{block_idx}",
                            type=BlockType.KEY_VALUE,
                            text=f"{k}: {v}",
                            page=1,
                            metadata={"key": str(k), "value": "" if v is None else str(v)},
                        )
                    )
                elif isinstance(v, list) and v and all(isinstance(item, dict) for item in v) and options.extract_tables:
                    keys = list({ik for item in v for ik in item.keys()})
                    rows = [keys] + [[str(item.get(ik, "")) for ik in keys] for item in v]
                    table_idx += 1
                    tid = f"t{table_idx}"
                    tdata = _table_rows_to_data(rows, table_id=tid, page=1, caption=str(k))
                    if tdata:
                        tables.append(tdata)
                        block_idx += 1
                        blocks.append(
                            DocumentBlock(
                                block_id=f"b{block_idx}",
                                type=BlockType.TABLE,
                                text=tdata.to_markdown(),
                                page=1,
                                metadata={"table_id": tid},
                            )
                        )
        elif isinstance(data, list) and data and all(isinstance(item, dict) for item in data) and options.extract_tables:
            keys = list({ik for item in data for ik in item.keys()})
            rows = [keys] + [[str(item.get(ik, "")) for ik in keys] for item in data]
            table_idx += 1
            tid = f"t{table_idx}"
            tdata = _table_rows_to_data(rows, table_id=tid, page=1, caption=file_path.name)
            if tdata:
                tables.append(tdata)
                block_idx += 1
                blocks.append(
                    DocumentBlock(
                        block_id=f"b{block_idx}",
                        type=BlockType.TABLE,
                        text=tdata.to_markdown(),
                        page=1,
                        metadata={"table_id": tid},
                    )
                )

        pretty = json.dumps(data, indent=2, ensure_ascii=False)
        block_idx += 1
        blocks.append(
            DocumentBlock(
                block_id=f"b{block_idx}",
                type=BlockType.CODE,
                text=pretty,
                page=1,
                metadata={"language": "json"},
            )
        )
        return blocks, tables, warnings

    # ------------------------------------------------------------------
    # TXT / LOG / XML / YAML / YML
    # ------------------------------------------------------------------
    def _parse_text_smart(
        self,
        file_path: Path,
        options: ProcessingOptions,
        ext: str = "txt",
    ) -> tuple[list[DocumentBlock], list[TableData], list[FormulaData], list[str]]:
        text, warnings = _read_text_with_fallback(file_path)
        formula_counter = [0]
        seen_formulas: set[str] = set()

        if ext == "xml":
            blocks = [
                DocumentBlock(
                    block_id="b1",
                    type=BlockType.CODE,
                    text=text.strip(),
                    page=1,
                    metadata={"language": "xml"},
                )
            ] if text.strip() else []
            return blocks, [], [], warnings

        blocks, tables, formulas, _, _ = self._parse_lines_to_structure(
            lines=text.splitlines(),
            page=1,
            options=options,
            block_idx=0,
            table_idx=0,
            formula_counter=formula_counter,
            seen_formulas=seen_formulas,
        )
        return blocks, tables, formulas, warnings

    def _parse_lines_to_structure(
        self,
        lines: list[str],
        page: int,
        options: ProcessingOptions,
        block_idx: int,
        table_idx: int,
        formula_counter: list[int],
        seen_formulas: set[str],
    ) -> tuple[list[DocumentBlock], list[TableData], list[FormulaData], int, int]:
        blocks: list[DocumentBlock] = []
        tables: list[TableData] = []
        formulas: list[FormulaData] = []

        i = 0
        n = len(lines)
        while i < n:
            line = lines[i]
            stripped = line.strip()
            if not stripped:
                i += 1
                continue

            # Pipe-delimited table
            if "|" in line and i + 1 < n and ("|" in lines[i + 1]):
                t_rows: list[list[str]] = []
                while i < n and lines[i].strip() and "|" in lines[i]:
                    if not _MD_TABLE_SEP_RE.match(lines[i]):
                        t_rows.append(_split_pipe_row(lines[i]))
                    i += 1
                if len(t_rows) >= 2 and options.extract_tables:
                    table_idx += 1
                    tid = f"t{table_idx}"
                    tdata = _table_rows_to_data(t_rows, table_id=tid, page=page)
                    if tdata:
                        tables.append(tdata)
                        block_idx += 1
                        blocks.append(
                            DocumentBlock(
                                block_id=f"b{block_idx}",
                                type=BlockType.TABLE,
                                text=tdata.to_markdown(),
                                page=page,
                                metadata={"table_id": tid},
                            )
                        )
                    continue
                # Not enough rows for table; emit as paragraphs
                for r in t_rows:
                    block_idx += 1
                    blocks.append(
                        DocumentBlock(block_id=f"b{block_idx}", type=BlockType.PARAGRAPH, text=" | ".join(r), page=page)
                    )
                continue

            # Whitespace/tab-aligned table (2+ consecutive lines with >=3 columns)
            cols_now = _WHITESPACE_COL_SPLIT_RE.split(stripped)
            if len(cols_now) >= 3 and options.extract_tables:
                t_rows = [cols_now]
                j = i + 1
                while j < n and lines[j].strip():
                    c_next = _WHITESPACE_COL_SPLIT_RE.split(lines[j].strip())
                    if len(c_next) >= 2 and abs(len(c_next) - len(cols_now)) <= 1:
                        t_rows.append(c_next)
                        j += 1
                    else:
                        break
                if len(t_rows) >= 2:
                    table_idx += 1
                    tid = f"t{table_idx}"
                    tdata = _table_rows_to_data(t_rows, table_id=tid, page=page)
                    if tdata:
                        tables.append(tdata)
                        block_idx += 1
                        blocks.append(
                            DocumentBlock(
                                block_id=f"b{block_idx}",
                                type=BlockType.TABLE,
                                text=tdata.to_markdown(),
                                page=page,
                                metadata={"table_id": tid},
                            )
                        )
                    i = j
                    continue

            # Formula block
            if stripped.startswith("$$") or stripped.startswith("\\["):
                end_tok = "$$" if stripped.startswith("$$") else "\\]"
                start_len = 2
                if stripped.endswith(end_tok) and len(stripped) > 4:
                    latex = stripped[start_len:-2].strip()
                    raw = stripped
                    i += 1
                else:
                    m_lines = [stripped[start_len:]] if len(stripped) > start_len else []
                    i += 1
                    while i < n and end_tok not in lines[i]:
                        m_lines.append(lines[i])
                        i += 1
                    if i < n:
                        i += 1
                    latex = "\n".join(m_lines).strip()
                    raw = f"$$\n{latex}\n$$"
                if latex:
                    block_idx += 1
                    blocks.append(DocumentBlock(block_id=f"b{block_idx}", type=BlockType.FORMULA, text=raw, page=page))
                    if options.extract_formulas and latex not in seen_formulas:
                        seen_formulas.add(latex)
                        formula_counter[0] += 1
                        formulas.append(
                            FormulaData(formula_id=f"f{formula_counter[0]}", page=page, latex=latex, raw_text=raw)
                        )
                continue

            # List item
            if stripped.startswith(("- ", "* ", "• ")) or re.match(r"^\d+[.)]\s+", stripped):
                item_text = re.sub(r"^(?:[-*•]|\d+[.)])\s+", "", stripped).strip()
                heading_lvl = _guess_heading_level(stripped)
                if heading_lvl is not None and re.match(r"^\d+(?:\.\d+)*[.)]?\s+[A-Z]", stripped) and len(stripped) < 70:
                    block_idx += 1
                    blocks.append(
                        DocumentBlock(
                            block_id=f"b{block_idx}",
                            type=BlockType.HEADING,
                            text=stripped,
                            level=heading_lvl,
                            page=page,
                        )
                    )
                else:
                    block_idx += 1
                    blocks.append(
                        DocumentBlock(block_id=f"b{block_idx}", type=BlockType.LIST_ITEM, text=item_text, page=page)
                    )
                if options.extract_formulas:
                    formulas.extend(
                        _extract_formulas(stripped, page=page, counter=formula_counter, seen=seen_formulas)
                    )
                i += 1
                continue

            # Heading heuristic
            lvl = _guess_heading_level(stripped)
            if lvl is not None:
                block_idx += 1
                btype = BlockType.TITLE if block_idx == 1 and page == 1 else BlockType.HEADING
                blocks.append(
                    DocumentBlock(
                        block_id=f"b{block_idx}",
                        type=btype,
                        text=stripped,
                        level=1 if btype == BlockType.TITLE else lvl,
                        page=page,
                    )
                )
                i += 1
                continue

            # Key-value line
            m_kv = _KV_RE.match(stripped)
            if m_kv and not stripped.startswith(("http://", "https://")):
                k, v = m_kv.group(1).strip(), m_kv.group(2).strip()
                block_idx += 1
                blocks.append(
                    DocumentBlock(
                        block_id=f"b{block_idx}",
                        type=BlockType.KEY_VALUE,
                        text=f"{k}: {v}",
                        page=page,
                        metadata={"key": k, "value": v},
                    )
                )
                if options.extract_formulas:
                    formulas.extend(
                        _extract_formulas(v, page=page, counter=formula_counter, seen=seen_formulas)
                    )
                i += 1
                continue

            # Regular paragraph (coalesce consecutive non-empty plain lines)
            para_lines = [stripped]
            i += 1
            while i < n:
                nxt = lines[i].strip()
                if (
                    not nxt
                    or nxt.startswith(("- ", "* ", "• ", "$$", "\\["))
                    or _guess_heading_level(nxt) is not None
                    or (_KV_RE.match(nxt) is not None and not nxt.startswith(("http://", "https://")))
                    or (len(_WHITESPACE_COL_SPLIT_RE.split(nxt)) >= 3)
                ):
                    break
                para_lines.append(nxt)
                i += 1
            para_text = " ".join(para_lines).strip()
            block_idx += 1
            blocks.append(
                DocumentBlock(block_id=f"b{block_idx}", type=BlockType.PARAGRAPH, text=para_text, page=page)
            )
            if options.extract_formulas:
                formulas.extend(
                    _extract_formulas(para_text, page=page, counter=formula_counter, seen=seen_formulas)
                )

        return blocks, tables, formulas, block_idx, table_idx
