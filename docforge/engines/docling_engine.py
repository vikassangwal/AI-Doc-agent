"""Optional adapter for docling-project/docling (MIT license)."""

from __future__ import annotations

import importlib.util
import mimetypes
import time
import uuid
from pathlib import Path

from docforge.core.base_engine import BaseEngine
from docforge.core.schema import (
    BlockType,
    DocumentBlock,
    DocumentMetadata,
    DocumentResult,
    ProcessingOptions,
    TableData,
)
from docforge.engines.native_engine import detect_languages


class DoclingEngine(BaseEngine):
    """Adapter for Docling (layout-aware PDF/Office/image to structured Markdown)."""

    engine_id = "docling"
    name = "Docling"
    repo = "docling-project/docling"
    repo_url = "https://github.com/docling-project/docling"
    license = "MIT"
    license_note = "Permissive MIT license — safe for commercial deployment."
    description = (
        "Advanced layout analysis, reading order recovery, table structure recognition, "
        "and formula extraction for PDFs, Office docs, HTML, and images."
    )
    strengths = [
        "State-of-the-art table structure recovery",
        "Preserves complex multi-column reading order",
        "Unified export to Markdown and JSON",
        "MIT license for commercial use",
    ]
    supported_formats = ["pdf", "docx", "pptx", "xlsx", "html", "htm", "md", "png", "jpg", "jpeg", "tiff"]
    install_command = "pip install docling"
    priority = 95
    requires_gpu = False

    def is_available(self) -> bool:
        return importlib.util.find_spec("docling") is not None

    def parse(
        self,
        file_path: Path,
        options: ProcessingOptions,
        original_filename: str | None = None,
    ) -> DocumentResult:
        if not self.is_available():
            raise RuntimeError(
                f"Engine '{self.engine_id}' is not installed. Run: {self.install_command}"
            )

        from docling.document_converter import DocumentConverter

        t0 = time.perf_counter()
        path = Path(file_path)
        display_name = original_filename or path.name
        ext = Path(display_name).suffix.lower().lstrip(".") or path.suffix.lower().lstrip(".")
        size_bytes = path.stat().st_size if path.exists() else 0
        mime_type = mimetypes.guess_type(display_name)[0] or "application/octet-stream"

        converter = DocumentConverter()
        conv_result = converter.convert(str(path))
        doc = conv_result.document

        markdown = doc.export_to_markdown() if hasattr(doc, "export_to_markdown") else ""
        plain_text = doc.export_to_text() if hasattr(doc, "export_to_text") else markdown

        blocks: list[DocumentBlock] = []
        tables: list[TableData] = []
        warnings: list[str] = []

        if options.extract_tables and hasattr(doc, "tables"):
            for idx, tbl in enumerate(doc.tables, start=1):
                try:
                    df = tbl.export_to_dataframe()
                    headers = [str(c) for c in df.columns.tolist()]
                    rows = [[str(v) for v in row] for row in df.values.tolist()]
                    page = 1
                    if getattr(tbl, "prov", None):
                        page = int(getattr(tbl.prov[0], "page_no", 1) or 1)
                    tables.append(
                        TableData(
                            table_id=f"t{idx}",
                            page=page,
                            headers=headers,
                            rows=rows,
                        )
                    )
                except Exception as exc:
                    warnings.append(f"Docling table {idx} conversion skipped: {exc}")

        if hasattr(doc, "iterate_items"):
            for idx, (item, level) in enumerate(doc.iterate_items(), start=1):
                text = getattr(item, "text", "") or ""
                if not text.strip():
                    continue
                label = str(getattr(item, "label", "")).lower()
                page = 1
                if getattr(item, "prov", None):
                    page = int(getattr(item.prov[0], "page_no", 1) or 1)
                if "title" in label:
                    btype = BlockType.TITLE
                elif "section_header" in label or "heading" in label:
                    btype = BlockType.HEADING
                elif "list" in label:
                    btype = BlockType.LIST_ITEM
                elif "formula" in label:
                    btype = BlockType.FORMULA
                elif "code" in label:
                    btype = BlockType.CODE
                else:
                    btype = BlockType.PARAGRAPH
                blocks.append(
                    DocumentBlock(
                        block_id=f"b{idx}",
                        type=btype,
                        text=text.strip(),
                        level=level if btype in {BlockType.TITLE, BlockType.HEADING} else None,
                        page=page,
                    )
                )

        if not blocks and markdown.strip():
            blocks.append(
                DocumentBlock(block_id="b1", type=BlockType.PARAGRAPH, text=markdown.strip(), page=1)
            )

        page_count = len(getattr(doc, "pages", {}) or {}) or 1
        primary_lang, detected_langs = detect_languages(plain_text or markdown, hint=options.language)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        metadata = DocumentMetadata(
            filename=display_name,
            extension=ext,
            mime_type=mime_type,
            size_bytes=size_bytes,
            page_count=page_count,
            word_count=len(plain_text.split()),
            char_count=len(plain_text),
            language=primary_lang,
            detected_languages=detected_langs,
            engine_used=self.engine_id,
            engine_reason="Docling layout-aware converter.",
            processing_time_ms=elapsed_ms,
        )

        return DocumentResult(
            doc_id=uuid.uuid4().hex[:12],
            metadata=metadata,
            markdown=markdown,
            plain_text=plain_text,
            blocks=blocks,
            tables=tables,
            formulas=[],
            warnings=warnings,
        )
