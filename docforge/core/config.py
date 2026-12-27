"""Core configuration and branding settings for DocForge AI."""

from __future__ import annotations

import os
from pydantic import BaseModel, Field


class AppSettings(BaseModel):
    """Runtime & branding configuration (customizable via env or Web UI)."""

    app_name: str = Field(
        default_factory=lambda: os.getenv("DOCFORGE_APP_NAME", "DocForge AI")
    )
    author_name: str = Field(
        default_factory=lambda: os.getenv("DOCFORGE_AUTHOR_NAME", "Vikas Sangwal")
    )
    tagline: str = Field(
        default_factory=lambda: os.getenv(
            "DOCFORGE_TAGLINE", "Unified AI Document Intelligence Studio"
        )
    )
    version: str = "1.0.0"
    default_engine: str = Field(
        default_factory=lambda: os.getenv("DOCFORGE_DEFAULT_ENGINE", "auto")
    )
    default_language: str = Field(
        default_factory=lambda: os.getenv("DOCFORGE_DEFAULT_LANGUAGE", "auto")
    )
    max_file_size_mb: int = 50


settings = AppSettings()
