"""Intelligent engine router for pluggable DocForge AI backends."""

from __future__ import annotations

from pathlib import Path

from docforge.core.base_engine import BaseEngine
from docforge.core.schema import DocumentResult, EngineInfo, ProcessingOptions
from docforge.engines.docling_engine import DoclingEngine
from docforge.engines.marker_engine import MarkerEngine
from docforge.engines.mineru_engine import MinerUEngine
from docforge.engines.native_engine import NativeEngine
from docforge.engines.paddleocr_engine import PaddleOCREngine
from docforge.engines.pymupdf_engine import PyMuPDFEngine
from docforge.engines.unstructured_engine import UnstructuredEngine

_IMAGE_EXTS = {"png", "jpg", "jpeg", "tiff", "tif", "bmp", "webp"}


class EngineRouter:
    """Registers all document processing engines and routes files to the best available one."""

    def __init__(self, engines: list[BaseEngine] | None = None) -> None:
        if engines is None:
            engines = [
                DoclingEngine(),
                PaddleOCREngine(),
                MinerUEngine(),
                MarkerEngine(),
                PyMuPDFEngine(),
                UnstructuredEngine(),
                NativeEngine(),
            ]
        self._engines: dict[str, BaseEngine] = {e.engine_id: e for e in engines}

    def list_engines(self) -> list[EngineInfo]:
        infos = [e.info() for e in self._engines.values()]
        infos.sort(key=lambda info: info.priority, reverse=True)
        return infos

    def get_engine(self, engine_id: str) -> BaseEngine | None:
        return self._engines.get(engine_id.lower().strip())

    def _get_native(self) -> BaseEngine:
        native = self._engines.get("native")
        if native is not None:
            return native
        return NativeEngine()

    def _pick_auto_engine(
        self,
        ext: str,
        options: ProcessingOptions,
    ) -> tuple[BaseEngine, str]:
        preferred_order: list[tuple[str, str]] = []

        # Images / scans or Indic/Hindi/multilingual OCR documents -> PaddleOCR first
        if ext in _IMAGE_EXTS:
            preferred_order.append(
                ("paddleocr", f"Image format (.{ext}) benefits from PaddleOCR.")
            )
            preferred_order.append(
                ("docling", f"Docling supports layout-aware OCR for .{ext}.")
            )
        elif options.language in {"hi", "multilingual"} and options.ocr_enabled:
            preferred_order.append(
                ("paddleocr", f"Language '{options.language}' with OCR enabled favors PaddleOCR.")
            )

        # Scientific / research papers with formulas -> MinerU or Docling
        if ext == "pdf" and (options.doc_type_hint == "research" or options.extract_formulas):
            preferred_order.append(
                ("mineru", "PDF with formulas/research hint favors MinerU.")
            )
            preferred_order.append(
                ("docling", "PDF layout and table structure favor Docling.")
            )
            preferred_order.append(
                ("marker", "Marker provides fast PDF-to-Markdown with formulas.")
            )

        # Invoices / complex tables / general PDFs -> Docling
        if ext == "pdf":
            preferred_order.append(
                ("docling", "Auto-routed PDF to Docling for best layout and table accuracy.")
            )
            preferred_order.append(
                ("marker", "Auto-routed PDF to Marker for fast Markdown conversion.")
            )
            preferred_order.append(
                ("pymupdf", "Auto-routed PDF to PyMuPDF for fast text extraction.")
            )
            preferred_order.append(
                ("unstructured", "Auto-routed PDF to Unstructured partitioner.")
            )
        elif ext in {"docx", "pptx"}:
            preferred_order.append(
                ("docling", f"Auto-routed .{ext} to Docling for layout-preserving extraction.")
            )
            preferred_order.append(
                ("unstructured", f"Auto-routed .{ext} to Unstructured partitioner.")
            )

        for engine_id, reason in preferred_order:
            engine = self._engines.get(engine_id)
            if engine and engine.is_available() and engine.supports_extension(ext):
                return engine, reason

        # Fallback: highest-priority available engine supporting this extension
        candidates = [
            e
            for e in self._engines.values()
            if e.is_available() and e.supports_extension(ext)
        ]
        if candidates:
            candidates.sort(key=lambda e: e.priority, reverse=True)
            best = candidates[0]
            if best.engine_id == "native":
                return (
                    best,
                    f"Auto-routed .{ext or 'file'} to built-in Native parser "
                    "(no higher-priority optional ML engine installed for this format).",
                )
            return best, f"Auto-routed .{ext or 'file'} to highest-priority available engine ({best.name})."

        return (
            self._get_native(),
            f"Auto-routed .{ext or 'file'} to built-in Native parser fallback.",
        )

    def select_engine(
        self,
        file_path: Path,
        options: ProcessingOptions,
        original_filename: str | None = None,
    ) -> tuple[BaseEngine, str]:
        display_name = original_filename or Path(file_path).name
        ext = Path(display_name).suffix.lower().lstrip(".") or Path(file_path).suffix.lower().lstrip(".")
        requested = (options.engine or "auto").lower().strip()

        if requested == "auto":
            return self._pick_auto_engine(ext, options)

        engine = self._engines.get(requested)
        if engine is not None and engine.is_available():
            return engine, f"Explicitly selected engine '{engine.name}'."

        fallback_engine, auto_reason = self._pick_auto_engine(ext, options)
        if engine is None:
            return (
                fallback_engine,
                f"Fallback: unknown engine '{requested}'; using '{fallback_engine.engine_id}'. {auto_reason}",
            )
        return (
            fallback_engine,
            f"Fallback: requested engine '{requested}' is not installed "
            f"(install with: {engine.install_command}); using '{fallback_engine.engine_id}'.",
        )

    def process(
        self,
        file_path: Path | str,
        options: ProcessingOptions | None = None,
        original_filename: str | None = None,
    ) -> DocumentResult:
        path = Path(file_path)
        opts = options or ProcessingOptions()
        engine, reason = self.select_engine(path, opts, original_filename=original_filename)
        fallback_happened = reason.startswith("Fallback:")

        try:
            result = engine.parse(path, opts, original_filename=original_filename)
        except Exception as exc:
            if engine.engine_id == "native":
                raise
            native = self._get_native()
            result = native.parse(path, opts, original_filename=original_filename)
            fallback_happened = True
            reason = (
                f"Fallback: engine '{engine.engine_id}' raised an error ({exc}); "
                "recovered with built-in Native parser."
            )

        result.metadata.engine_reason = reason
        if fallback_happened and reason not in result.warnings:
            result.warnings.insert(0, reason)
        return result


engine_router = EngineRouter()
