from dataclasses import dataclass
from uuid import UUID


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
    """A generated answer and its supporting source references."""

    answer: str
    sources: tuple[SourceReference, ...]
