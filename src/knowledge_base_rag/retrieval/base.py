from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol
from uuid import UUID


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """A document chunk returned by semantic retrieval."""

    chunk_id: UUID
    document_id: UUID
    filename: str
    content: str
    chunk_index: int
    page_number: int | None
    similarity: float


class RetrievalRepository(Protocol):
    """Interface for retrieving relevant document chunks."""

    async def search(
        self,
        query_embedding: Sequence[float],
        document_ids: Sequence[UUID],
        limit: int,
    ) -> list[RetrievedChunk]:
        """Return the most similar chunks within the allowed documents."""
        ...
