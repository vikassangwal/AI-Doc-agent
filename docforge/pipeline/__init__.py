"""Advanced offline AI document pipeline modules for DocForge AI."""

from docforge.pipeline.chunker import chunk_document
from docforge.pipeline.diff import compare_documents
from docforge.pipeline.exporter import (
    export_chunks_jsonl,
    export_html,
    export_json,
    export_markdown,
    export_tables_csv,
)
from docforge.pipeline.extractor import extract_entities
from docforge.pipeline.search import DocumentIndex

__all__ = [
    "chunk_document",
    "extract_entities",
    "DocumentIndex",
    "export_markdown",
    "export_json",
    "export_html",
    "export_tables_csv",
    "export_chunks_jsonl",
    "compare_documents",
]
