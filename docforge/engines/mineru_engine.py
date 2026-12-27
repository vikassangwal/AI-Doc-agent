"""Optional adapter for opendatalab/MinerU (complex layouts, tables, formulas)."""

from __future__ import annotations

import importlib.util
import mimetypes
import tempfile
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


class MinerUEngine(BaseEngine):
    """Adapter for MinerU (magic-pdf) — excels at academic PDFs, complex tables, and LaTeX formulas."""

    engine_id = "mineru"
    name = "MinerU (magic-pdf)"
    repo = "opendatalab/MinerU"
    repo_url = "https://github.com/opendatalab/MinerU"
    license = "AGPL-3.0 / Custom"
    license_note = (
        "Check upstream MinerU license terms before commercial/SaaS redistribution."
    )
    description = (
        "High-precision PDF-to-Markdown engine built for scientific papers, complex "
        "multi-column layouts, embedded tables, and LaTeX equation recovery."
    )
    strengths = [
        "Excellent LaTeX formula recovery",
        "Handles complex academic/scientific PDF layouts",
        "Accurate HTML/Markdown table reconstruction",
        "Automatic header/footer denoising",
    ]
    supported_formats = ["pdf"]
    install_command = "pip install magic-pdf[full]"
    priority = 88
    requires_gpu = True

    def is_available(self) -> bool:
        return (
            importlib.util.find_spec("magic_pdf") is not None
            or importlib.util.find_spec("mineru") is not None
        )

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

        t0 = time.perf_counter()
        path = Path(file_path)
        display_name = original_filename or path.name
        ext = Path(display_name).suffix.lower().lstrip(".") or path.suffix.lower().lstrip(".")
        size_bytes = path.stat().st_size if path.exists() else 0
        mime_type = mimetypes.guess_type(display_name)[0] or "application/pdf"
        warnings: list[str] = []

        markdown = ""
        if importlib.util.find_spec("magic_pdf") is not None:
            from magic_pdf.data.data_reader_writer import FileBasedDataWriter
            from magic_pdf.data.dataset import PymuDocDataset
            from magic_pdf.model.doc_analyze_by_custom_model import doc_analyze

            with tempfile.TemporaryDirectory() as tmpdir:
                out_dir = Path(tmpdir)
                img_writer = FileBasedDataWriter(str(out_dir / "images"))
                md_writer = FileBasedDataWriter(str(out_dir))
                ds = PymuDocDataset(path.read_bytes())
                infer = ds.apply(doc_analyze, ocr=options.ocr_enabled)
                pipe = infer.pipe_ocr_mode(img_writer) if options.ocr_enabled else infer.pipe_txt_mode(img_writer)
                stem = path.stem
                pipe.dump_md(md_writer, f"{stem}.md", "images")
                md_file = out_dir / f"{stem}.md"
                if md_file.exists():
                    markdown = md_file.read_text(encoding="utf-8", errors="replace")
        else:
            raise RuntimeError(
                "mineru package detected, but magic_pdf pipeline API is unavailable in this environment."
            )

        plain_text = markdown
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
            engine_reason="MinerU layout, table, and formula pipeline.",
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
            warnings=warnings,
        )
