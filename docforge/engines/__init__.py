"""Pluggable document processing engines for DocForge AI."""

from docforge.engines.docling_engine import DoclingEngine
from docforge.engines.marker_engine import MarkerEngine
from docforge.engines.mineru_engine import MinerUEngine
from docforge.engines.native_engine import NativeEngine
from docforge.engines.paddleocr_engine import PaddleOCREngine
from docforge.engines.pymupdf_engine import PyMuPDFEngine
from docforge.engines.router import EngineRouter, engine_router
from docforge.engines.unstructured_engine import UnstructuredEngine

__all__ = [
    "DoclingEngine",
    "EngineRouter",
    "MarkerEngine",
    "MinerUEngine",
    "NativeEngine",
    "PaddleOCREngine",
    "PyMuPDFEngine",
    "UnstructuredEngine",
    "engine_router",
]
