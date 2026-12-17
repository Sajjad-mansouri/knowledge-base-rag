import math
from collections.abc import Sequence
from uuid import UUID

from knowledge_base_rag.embeddings.base import EmbeddingProvider
from knowledge_base_rag.retrieval.base import (
    RetrievalRepository,
    RetrievedChunk,
)

DEFAULT_RETRIEVAL_LIMIT = 5
MAX_RETRIEVAL_LIMIT = 20
EMBEDDING_DIMENSIONS = 1536


class RetrievalError(Exception):
    """Raised when semantic retrieval fails."""


class RetrievalService:
    """Coordinate query embedding generation and semantic retrieval."""

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        repository: RetrievalRepository,
    ) -> None:
        self.embedding_provider = embedding_provider
        self.repository = repository

    async def search(
        self,
        query: str,
        document_ids: Sequence[UUID],
        limit: int = DEFAULT_RETRIEVAL_LIMIT,
    ) -> list[RetrievedChunk]:
        """Retrieve relevant chunks within the specified document scope."""

        normalized_query = query.strip()

        if not normalized_query:
            raise ValueError("Query must not be empty.")

        if limit <= 0 or limit > MAX_RETRIEVAL_LIMIT:
            raise ValueError(f"Limit must be between 1 and {MAX_RETRIEVAL_LIMIT}.")

        if not document_ids:
            return []

        query_embedding = await self.embedding_provider.embed_query(normalized_query)

        self._validate_embedding(query_embedding)

        return await self.repository.search(
            query_embedding=query_embedding,
            document_ids=document_ids,
            limit=limit,
        )

    @staticmethod
    def _validate_embedding(embedding: Sequence[float]) -> None:
        if len(embedding) != EMBEDDING_DIMENSIONS:
            raise RetrievalError("Query embedding has invalid dimensions.")

        try:
            if not all(math.isfinite(value) for value in embedding):
                raise RetrievalError("Query embedding is invalid.")

            norm = math.hypot(*embedding)
        except (TypeError, ValueError, OverflowError) as exc:
            raise RetrievalError("Query embedding is invalid.") from exc

        if not math.isfinite(norm) or norm == 0.0:
            raise RetrievalError("Query embedding is invalid.")
