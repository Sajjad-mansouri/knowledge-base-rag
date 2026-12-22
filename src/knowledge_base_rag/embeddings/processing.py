import math
from collections.abc import Sequence

from knowledge_base_rag.documents.chunking import DocumentChunk
from knowledge_base_rag.embeddings.base import EmbeddingProvider


class EmbeddingProcessingError(Exception):
    """Raised when embedding processing fails."""


async def embed_chunks(
    chunks: Sequence[DocumentChunk],
    embedding_provider: EmbeddingProvider,
) -> tuple[tuple[DocumentChunk, list[float]], ...]:
    """Generate embeddings and associate them with their document chunks."""

    if not chunks:
        return ()

    embeddings = await embedding_provider.embed_documents(
        [chunk.content for chunk in chunks]
    )

    if len(embeddings) != len(chunks):
        raise EmbeddingProcessingError(
            "The embedding provider returned an unexpected number of embeddings."
        )

    results: list[tuple[DocumentChunk, list[float]]] = []

    for chunk, embedding in zip(chunks, embeddings, strict=True):
        if len(embedding) != 1536:
            raise EmbeddingProcessingError(
                "The embedding provider returned an embedding with invalid dimensions."
            )
        if any(isinstance(value, bool) for value in embedding):
            raise EmbeddingProcessingError(
                "The embedding provider returned an invalid embedding vector."
            )
        try:
            if not all(math.isfinite(value) for value in embedding):
                raise EmbeddingProcessingError(
                    "The embedding provider returned an invalid embedding vector."
                )

            norm = math.hypot(*embedding)
        except (TypeError, ValueError, OverflowError) as exc:
            raise EmbeddingProcessingError(
                "The embedding provider returned an invalid embedding vector."
            ) from exc

        if not math.isfinite(norm) or norm == 0.0:
            raise EmbeddingProcessingError(
                "The embedding provider returned an invalid embedding vector."
            )

        results.append((chunk, embedding))

    return tuple(results)
