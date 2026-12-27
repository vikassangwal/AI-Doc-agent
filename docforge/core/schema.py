"""Unified Pydantic schema for all DocForge AI document processing engines."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal
from pydantic import BaseModel, Field


class BlockType(str, Enum):
    TITLE = "title"
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST_ITEM = "list_item"
    TABLE = "table"
    FORMULA = "formula"
    CODE = "code"
    IMAGE = "image"
    QUOTE = "quote"
    PAGE_BREAK = "page_break"
    KEY_VALUE = "key_value"


class BoundingBox(BaseModel):
    page: int = 1
    x0: float = 0.0
    y0: float = 0.0
    x1: float = 0.0
    y1: float = 0.0


class TableData(BaseModel):
    """Normalized table representation extracted from any document format."""

    table_id: str
    page: int = 1
    caption: str | None = None
    headers: list[str] = Field(default_factory=list)
    rows: list[list[str]] = Field(default_factory=list)

    def to_markdown(self) -> str:
        if not self.headers and not self.rows:
            return ""
        cols = self.headers if self.headers else [f"Col {i+1}" for i in range(len(self.rows[0]))]
        header_line = "| " + " | ".join(str(c).replace("\n", " ").strip() for c in cols) + " |"
        sep_line = "| " + " | ".join("---" for _ in cols) + " |"
        body_lines = []
        for row in self.rows:
            padded = list(row) + [""] * max(0, len(cols) - len(row))
            body_lines.append(
                "| " + " | ".join(str(c).replace("\n", " ").strip() for c in padded[: len(cols)]) + " |"
            )
        return "\n".join([header_line, sep_line, *body_lines])


class FormulaData(BaseModel):
    formula_id: str
    page: int = 1
    latex: str
    raw_text: str = ""


class DocumentBlock(BaseModel):
    block_id: str
    type: BlockType = BlockType.PARAGRAPH
    text: str = ""
    level: int | None = None  # heading level 1..6
    page: int = 1
    bbox: BoundingBox | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentMetadata(BaseModel):
    filename: str
    extension: str
    mime_type: str = "application/octet-stream"
    size_bytes: int = 0
    page_count: int = 1
    word_count: int = 0
    char_count: int = 0
    language: str = "auto"
    detected_languages: list[str] = Field(default_factory=list)
    engine_used: str = "native"
    engine_reason: str = ""
    processing_time_ms: float = 0.0
    processed_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    extra: dict[str, Any] = Field(default_factory=dict)


class ProcessingOptions(BaseModel):
    engine: str = "auto"  # auto | native | docling | paddleocr | mineru | marker | unstructured | pymupdf
    language: str = "auto"  # auto | en | hi | multilingual
    ocr_enabled: bool = True
    extract_tables: bool = True
    extract_formulas: bool = True
    preserve_layout: bool = True
    chunk_size: int = 500
    chunk_overlap: int = 80
    chunk_strategy: Literal["semantic", "recursive", "sliding"] = "semantic"
    doc_type_hint: str = "auto"  # auto | invoice | contract | research | general


class DocumentResult(BaseModel):
    """Canonical unified output returned by every DocForge AI engine adapter."""

    doc_id: str
    metadata: DocumentMetadata
    markdown: str = ""
    plain_text: str = ""
    blocks: list[DocumentBlock] = Field(default_factory=list)
    tables: list[TableData] = Field(default_factory=list)
    formulas: list[FormulaData] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class EngineInfo(BaseModel):
    id: str
    name: str
    repo: str
    repo_url: str
    available: bool
    license: str
    license_note: str
    description: str
    strengths: list[str] = Field(default_factory=list)
    supported_formats: list[str] = Field(default_factory=list)
    install_command: str
    priority: int = 50
    requires_gpu: bool = False


class ChunkResult(BaseModel):
    chunk_id: str
    index: int
    text: str
    heading: str | None = None
    page: int = 1
    char_count: int = 0
    word_count: int = 0
    token_estimate: int = 0
    strategy: str = "semantic"


class EntityExtraction(BaseModel):
    doc_type_detected: str = "general"
    summary: str = ""
    key_values: dict[str, Any] = Field(default_factory=dict)
    entities: dict[str, list[str]] = Field(default_factory=dict)
    line_items: list[dict[str, Any]] = Field(default_factory=list)
    confidence: float = 0.0
    warnings: list[str] = Field(default_factory=list)


class SearchHit(BaseModel):
    doc_id: str
    filename: str
    chunk_id: str
    score: float
    snippet: str
    heading: str | None = None
    page: int = 1
