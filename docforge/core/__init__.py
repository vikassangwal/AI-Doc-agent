"""Core package exports."""

from docforge.core.base_engine import BaseEngine
from docforge.core.config import AppSettings, settings
from docforge.core.schema import (
    BlockType,
    BoundingBox,
    ChunkResult,
    DocumentBlock,
    DocumentMetadata,
    DocumentResult,
    EngineInfo,
    EntityExtraction,
    FormulaData,
    ProcessingOptions,
    SearchHit,
    TableData,
)

__all__ = [
    "AppSettings",
    "BaseEngine",
    "BlockType",
    "BoundingBox",
    "ChunkResult",
    "DocumentBlock",
    "DocumentMetadata",
    "DocumentResult",
    "EngineInfo",
    "EntityExtraction",
    "FormulaData",
    "ProcessingOptions",
    "SearchHit",
    "TableData",
    "settings",
]
