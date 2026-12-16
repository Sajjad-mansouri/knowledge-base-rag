from collections.abc import Sequence
from typing import Protocol


class EmbeddingProvider(Protocol):
    """Interface for document and query embedding providers."""

    async def embed_documents(
        self,
        texts: Sequence[str],
    ) -> list[list[float]]:
        """Generate embeddings for multiple document texts."""
        ...

    async def embed_query(
        self,
        text: str,
    ) -> list[float]:
        """Generate an embedding for a single query."""
        ...


class TokenCounter(Protocol):
    """Interface for counting model-specific input tokens."""

    async def count_tokens(self, text: str) -> int:
        """Return the number of tokens in the given text."""
        ...
