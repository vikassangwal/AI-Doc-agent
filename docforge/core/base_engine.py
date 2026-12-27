"""Base interface for pluggable DocForge AI document processing engines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from docforge.core.schema import DocumentResult, EngineInfo, ProcessingOptions


class BaseEngine(ABC):
    """Every document AI backend implements this unified adapter contract."""

    engine_id: str = "base"
    name: str = "Base Engine"
    repo: str = ""
    repo_url: str = ""
    license: str = "MIT"
    license_note: str = ""
    description: str = ""
    strengths: list[str] = []
    supported_formats: list[str] = []
    install_command: str = ""
    priority: int = 50
    requires_gpu: bool = False

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if the underlying library/backend is installed and usable."""

    def supports_extension(self, ext: str) -> bool:
        normalized = ext.lower().lstrip(".")
        return normalized in self.supported_formats or "*" in self.supported_formats

    def info(self) -> EngineInfo:
        return EngineInfo(
            id=self.engine_id,
            name=self.name,
            repo=self.repo,
            repo_url=self.repo_url,
            available=self.is_available(),
            license=self.license,
            license_note=self.license_note,
            description=self.description,
            strengths=list(self.strengths),
            supported_formats=list(self.supported_formats),
            install_command=self.install_command,
            priority=self.priority,
            requires_gpu=self.requires_gpu,
        )

    @abstractmethod
    def parse(
        self,
        file_path: Path,
        options: ProcessingOptions,
        original_filename: str | None = None,
    ) -> DocumentResult:
        """Parse a file into the canonical DocumentResult schema."""
