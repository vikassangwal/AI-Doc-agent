"""Optional adapter for pymupdf/PyMuPDF (fast PDF extraction)."""

from __future__ import annotations

import importlib.util
import mimetypes
import time
import uuid
from pathlib import Path

from docforge.core.base_engine import BaseEngine
from docforge.core.schema import (
    BlockType,
    BoundingBox,
    DocumentBlock,
    DocumentMetadata,
    DocumentResult,
    ProcessingOptions,
)
from docforge.engines.native_engine import detect_languages


class PyMuPDFEngine(BaseEngine):
    """Adapter for PyMuPDF (fitz) — ultra-fast PDF, XPS, and e-book text/layout extraction."""

    engine_id = "pymupdf"
    name = "PyMuPDF (fitz)"
    repo = "pymupdf/PyMuPDF"
    repo_url = "https://github.com/pymupdf/PyMuPDF"
    license = "AGPL-3.0 / Commercial"
    license_note = (
        "Dual-licensed under AGPL-3.0 or a commercial license from Artifex. "
        "Obtain a commercial license for closed-source proprietary products."
    )
    description = (
        "Ultra-fast C-backed PDF extraction library providing accurate text blocks, "
        "bounding boxes, and metadata with very low memory footprint."
    )
    strengths = [
        "Extremely fast PDF parsing on CPU",
        "Accurate block bounding boxes",
        "Low memory footprint",
    ]
    supported_formats = ["pdf", "xps", "epub", "mobi", "cbz"]
    install_command = "pip install pymupdf"
    priority = 80
    requires_gpu = False

    def is_available(self) -> bool:
        return importlib.util.find_spec("fitz") is not None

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

        import fitz

        t0 = time.perf_counter()
        path = Path(file_path)
        display_name = original_filename or path.name
        ext = Path(display_name).suffix.lower().lstrip(".") or path.suffix.lower().lstrip(".")
        size_bytes = path.stat().st_size if path.exists() else 0
        mime_type = mimetypes.guess_type(display_name)[0] or "application/pdf"

        blocks: list[DocumentBlock] = []
        md_parts: list[str] = []
        block_idx = 0

        doc = fitz.open(str(path))
        try:
            page_count = len(doc)
            for page_num, page in enumerate(doc, start=1):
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
                    md_parts.append(f"\n---\n<!-- Page {page_num} -->\n")
                for b in page.get_text("blocks"):
                    if len(b) < 5:
                        continue
                    x0, y0, x1, y1, text = b[0], b[1], b[2], b[3], str(b[4]).strip()
                    if not text:
                        continue
                    block_idx += 1
                    blocks.append(
                        DocumentBlock(
                            block_id=f"b{block_idx}",
                            type=BlockType.PARAGRAPH,
                            text=text,
                            page=page_num,
                            bbox=BoundingBox(
                                page=page_num,
                                x0=float(x0),
                                y0=float(y0),
                                x1=float(x1),
                                y1=float(y1),
                            ),
                        )
                    )
                    md_parts.append(text)
        finally:
            doc.close()

        markdown = "\n\n".join(md_parts).strip()
        plain_text = "\n\n".join(
            b.text for b in blocks if b.type != BlockType.PAGE_BREAK
        ).strip()
        primary_lang, detected_langs = detect_languages(plain_text, hint=options.language)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        metadata = DocumentMetadata(
            filename=display_name,
            extension=ext,
            mime_type=mime_type,
            size_bytes=size_bytes,
            page_count=max(1, page_count),
            word_count=len(plain_text.split()),
            char_count=len(plain_text),
            language=primary_lang,
            detected_languages=detected_langs,
            engine_used=self.engine_id,
            engine_reason="PyMuPDF (fitz) fast C-backed extractor.",
            processing_time_ms=elapsed_ms,
        )

        return DocumentResult(
            doc_id=uuid.uuid4().hex[:12],
            metadata=metadata,
            markdown=markdown,
            plain_text=plain_text,
            blocks=blocks,
            tables=[],
            formulas=[],
            warnings=[],
        )
