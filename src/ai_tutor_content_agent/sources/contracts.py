"""Immutable provenance records and the local source loading port."""

from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

SourceFormat = Literal["markdown", "text", "vtt", "yaml", "pdf"]


class _SourceModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class SourceDocument(_SourceModel):
    """Identify a source file by its relative path and raw byte digest."""

    doc_id: str
    relative_path: str
    format: SourceFormat
    content_sha256: str
    byte_size: int = Field(ge=0)


class SourceSpan(_SourceModel):
    """Pin normalized text to a locator and half-open character offsets."""

    span_id: str
    doc_id: str
    relative_path: str
    format: SourceFormat
    locator: str
    start_offset: int = Field(ge=0)
    end_offset: int = Field(ge=0)
    text: str
    text_sha256: str


class SourceBundle(_SourceModel):
    """Collect the documents and spans in one source tree."""

    root_sha256: str
    documents: tuple[SourceDocument, ...]
    spans: tuple[SourceSpan, ...]


class SourceLoadError(Exception):
    """Report an unreadable or invalid source."""


class UnsupportedSourceError(SourceLoadError):
    """Report a file format unsupported by the source loader."""


class PdfSupportUnavailableError(SourceLoadError):
    """Report that the optional PDF dependency is unavailable."""


class SourceLoaderPort(Protocol):
    """Read local course content into a source bundle."""

    def load(self, root: Path) -> SourceBundle:
        """Load one source file or a directory tree."""
        ...
