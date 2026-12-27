"""Optional adapter for Unstructured-IO/unstructured (Apache 2.0 license)."""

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


class UnstructuredEngine(BaseEngine):
    """Adapter for Unstructured.io universal document partitioning."""

    engine_id = "unstructured"
    name = "Unstructured"
    repo = "Unstructured-IO/unstructured"
    repo_url = "https://github.com/Unstructured-IO/unstructured"
    license = "Apache-2.0"
    license_note = "Permissive Apache 2.0 license — safe for commercial deployment."
    description = (
        "Universal ETL partitioner supporting PDFs, Office suites, emails, HTML, "
        "and images with element-level metadata for RAG ingestion."
    )
    strengths = [
        "Broadest format coverage (including email/EPUB/RTF)",
        "RAG-friendly element partitioning",
        "Apache 2.0 license",
    ]
    supported_formats = [
        "pdf", "docx", "doc", "pptx", "xlsx", "html", "htm", "md", "txt",
        "csv", "tsv", "eml", "msg", "rtf", "epub", "xml",
    ]
    install_command = "pip install unstructured[all-docs]"
    priority = 75
    requires_gpu = False

    def is_available(self) -> bool:
        return importlib.util.find_spec("unstructured") is not None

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

        from unstructured.partition.auto import partition

        t0 = time.perf_counter()
        path = Path(file_path)
        display_name = original_filename or path.name
        ext = Path(display_name).suffix.lower().lstrip(".") or path.suffix.lower().lstrip(".")
        size_bytes = path.stat().st_size if path.exists() else 0
        mime_type = mimetypes.guess_type(display_name)[0] or "application/octet-stream"

        elements = partition(filename=str(path))
        blocks: list[DocumentBlock] = []
        md_parts: list[str] = []
        max_page = 1

        for idx, el in enumerate(elements, start=1):
            text = str(el).strip()
            if not text:
                continue
            category = type(el).__name__.lower()
            el_meta = getattr(el, "metadata", None)
            page = int(getattr(el_meta, "page_number", 1) or 1) if el_meta else 1
            max_page = max(max_page, page)

            if "title" in category:
                btype = BlockType.TITLE
                md_parts.append(f"# {text}")
            elif "header" in category:
                btype = BlockType.HEADING
                md_parts.append(f"## {text}")
            elif "list" in category:
                btype = BlockType.LIST_ITEM
                md_parts.append(f"- {text}")
            elif "table" in category:
                btype = BlockType.TABLE
                md_parts.append(text)
            elif "formula" in category:
                btype = BlockType.FORMULA
                md_parts.append(f"$$\n{text}\n$$")
            else:
                btype = BlockType.PARAGRAPH
                md_parts.append(text)

            blocks.append(
                DocumentBlock(
                    block_id=f"b{idx}",
                    type=btype,
                    text=text,
                    page=page,
                    metadata={"category": type(el).__name__},
                )
            )

        markdown = "\n\n".join(md_parts).strip()
        plain_text = "\n\n".join(b.text for b in blocks).strip()
        primary_lang, detected_langs = detect_languages(plain_text, hint=options.language)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        metadata = DocumentMetadata(
            filename=display_name,
            extension=ext,
            mime_type=mime_type,
            size_bytes=size_bytes,
            page_count=max_page,
            word_count=len(plain_text.split()),
            char_count=len(plain_text),
            language=primary_lang,
            detected_languages=detected_langs,
            engine_used=self.engine_id,
            engine_reason="Unstructured universal element partitioner.",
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
