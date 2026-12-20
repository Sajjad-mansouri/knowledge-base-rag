from dataclasses import dataclass
from typing import Literal
from uuid import UUID

GenerationBehavior = Literal["answer", "abstain"]


@dataclass(frozen=True, slots=True)
class GenerationResult:
    """A generated answer and its behavior classification."""

    answer: str
    behavior: GenerationBehavior


@dataclass(frozen=True, slots=True)
class SourceReference:
    """A source chunk used to generate a RAG response."""

    chunk_id: UUID
    document_id: UUID
    filename: str
    chunk_index: int
    page_number: int | None
    similarity: float


@dataclass(frozen=True, slots=True)
class RAGResponse:
    """A generated answer, its behavior, and supporting source references."""

    answer: str
    behavior: GenerationBehavior
    sources: tuple[SourceReference, ...]
