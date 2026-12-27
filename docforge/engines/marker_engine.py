"""Optional adapter for datalab-to/marker (fast PDF-to-Markdown)."""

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
)
from docforge.engines.native_engine import detect_languages


class MarkerEngine(BaseEngine):
    """Adapter for Marker — fast PDF-to-Markdown conversion."""

    engine_id = "marker"
    name = "Marker"
    repo = "datalab-to/marker"
    repo_url = "https://github.com/datalab-to/marker"
    license = "GPL-3.0 / OpenRAIL-M"
    license_note = (
        "GPL-3.0 code license with OpenRAIL-M modified model weights; "
        "review commercial licensing terms before SaaS deployment."
    )
    description = (
        "Fast deep-learning PDF-to-Markdown converter with equation, table, "
        "and code block formatting."
    )
    strengths = [
        "Fast batch PDF-to-Markdown conversion",
        "Good equation and code block preservation",
        "Removes headers/footers and artifacts automatically",
    ]
    supported_formats = ["pdf", "epub", "mobi", "xps"]
    install_command = "pip install marker-pdf"
    priority = 85
    requires_gpu = False

    def is_available(self) -> bool:
        return importlib.util.find_spec("marker") is not None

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

        from marker.converters.pdf import PdfConverter
        from marker.models import create_model_dict
        from marker.output import text_from_rendered

        t0 = time.perf_counter()
        path = Path(file_path)
        display_name = original_filename or path.name
        ext = Path(display_name).suffix.lower().lstrip(".") or path.suffix.lower().lstrip(".")
        size_bytes = path.stat().st_size if path.exists() else 0
        mime_type = mimetypes.guess_type(display_name)[0] or "application/pdf"

        converter = PdfConverter(artifact_dict=create_model_dict())
        rendered = converter(str(path))
        markdown, _, _ = text_from_rendered(rendered)
        plain_text = markdown or ""

        blocks = [
            DocumentBlock(block_id="b1", type=BlockType.PARAGRAPH, text=markdown.strip(), page=1)
        ] if markdown.strip() else []

        primary_lang, detected_langs = detect_languages(plain_text, hint=options.language)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        metadata = DocumentMetadata(
            filename=display_name,
            extension=ext,
            mime_type=mime_type,
            size_bytes=size_bytes,
            page_count=1,
            word_count=len(plain_text.split()),
            char_count=len(plain_text),
            language=primary_lang,
            detected_languages=detected_langs,
            engine_used=self.engine_id,
            engine_reason="Marker PDF-to-Markdown converter.",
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
