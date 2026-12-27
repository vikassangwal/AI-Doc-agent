"""Optional adapter for PaddlePaddle/PaddleOCR (Apache 2.0 license)."""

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


class PaddleOCREngine(BaseEngine):
    """Adapter for PaddleOCR — excels at multilingual/Hindi/Indic OCR and scanned documents."""

    engine_id = "paddleocr"
    name = "PaddleOCR"
    repo = "PaddlePaddle/PaddleOCR"
    repo_url = "https://github.com/PaddlePaddle/PaddleOCR"
    license = "Apache-2.0"
    license_note = "Permissive Apache 2.0 license — safe for commercial deployment."
    description = (
        "High-accuracy multilingual OCR engine supporting 80+ languages including "
        "Hindi (Devanagari), English, and CJK, ideal for scanned PDFs and photos."
    )
    strengths = [
        "Excels at Hindi/Devanagari and multilingual OCR",
        "Strong accuracy on scanned PDFs and skewed images",
        "Provides line-level bounding boxes",
        "Apache 2.0 license",
    ]
    supported_formats = ["pdf", "png", "jpg", "jpeg", "tiff", "tif", "bmp", "webp"]
    install_command = "pip install paddleocr paddlepaddle"
    priority = 90
    requires_gpu = False

    def is_available(self) -> bool:
        return importlib.util.find_spec("paddleocr") is not None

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

        from paddleocr import PaddleOCR

        t0 = time.perf_counter()
        path = Path(file_path)
        display_name = original_filename or path.name
        ext = Path(display_name).suffix.lower().lstrip(".") or path.suffix.lower().lstrip(".")
        size_bytes = path.stat().st_size if path.exists() else 0
        mime_type = mimetypes.guess_type(display_name)[0] or "application/octet-stream"

        lang = "hi" if options.language == "hi" else "en"
        ocr = PaddleOCR(use_angle_cls=True, lang=lang, show_log=False)
        raw_pages = ocr.ocr(str(path), cls=True) or []

        blocks: list[DocumentBlock] = []
        lines_out: list[str] = []
        block_idx = 0

        for page_num, page_items in enumerate(raw_pages, start=1):
            if not page_items:
                continue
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
            for item in page_items:
                if not item or len(item) < 2:
                    continue
                quad, (text, conf) = item[0], item[1]
                text = str(text).strip()
                if not text:
                    continue
                xs = [pt[0] for pt in quad] if quad else [0.0]
                ys = [pt[1] for pt in quad] if quad else [0.0]
                block_idx += 1
                blocks.append(
                    DocumentBlock(
                        block_id=f"b{block_idx}",
                        type=BlockType.PARAGRAPH,
                        text=text,
                        page=page_num,
                        bbox=BoundingBox(
                            page=page_num,
                            x0=float(min(xs)),
                            y0=float(min(ys)),
                            x1=float(max(xs)),
                            y1=float(max(ys)),
                        ),
                        metadata={"confidence": round(float(conf), 4)},
                    )
                )
                lines_out.append(text)

        plain_text = "\n".join(lines_out).strip()
        markdown = plain_text
        page_count = max(1, len(raw_pages))
        primary_lang, detected_langs = detect_languages(plain_text, hint=options.language)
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
            engine_reason="PaddleOCR multilingual OCR engine.",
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
