import asyncio
from unittest.mock import AsyncMock

import pytest

from knowledge_base_rag.documents.chunking import DocumentChunk
from knowledge_base_rag.embeddings.base import EmbeddingProvider
from knowledge_base_rag.embeddings.processing import (
    EmbeddingProcessingError,
    embed_chunks,
)


@pytest.fixture
def chunks() -> tuple[DocumentChunk, ...]:
    return (
        DocumentChunk(
            content="First chunk",
            chunk_index=0,
            page_number=1,
            token_count=10,
        ),
        DocumentChunk(
            content="Second chunk",
            chunk_index=1,
            page_number=2,
            token_count=12,
        ),
    )


@pytest.fixture
def embedding_provider() -> AsyncMock:
    return AsyncMock(spec=EmbeddingProvider)


@pytest.mark.asyncio
async def test_embed_chunks_returns_empty_tuple_without_api_call(
    embedding_provider: AsyncMock,
) -> None:
    result = await embed_chunks(
        chunks=(),
        embedding_provider=embedding_provider,
    )

    assert result == ()
    embedding_provider.embed_documents.assert_not_awaited()


@pytest.mark.asyncio
async def test_embed_chunks_associates_embeddings_with_chunks(
    chunks: tuple[DocumentChunk, ...],
    embedding_provider: AsyncMock,
) -> None:
    first_embedding = [0.1] * 1536
    second_embedding = [0.2] * 1536

    embedding_provider.embed_documents.return_value = [
        first_embedding,
        second_embedding,
    ]

    result = await embed_chunks(
        chunks=chunks,
        embedding_provider=embedding_provider,
    )

    assert result == (
        (chunks[0], first_embedding),
        (chunks[1], second_embedding),
    )

    embedding_provider.embed_documents.assert_awaited_once_with(
        ["First chunk", "Second chunk"]
    )


@pytest.mark.asyncio
async def test_embed_chunks_rejects_unexpected_embedding_count(
    chunks: tuple[DocumentChunk, ...],
    embedding_provider: AsyncMock,
) -> None:
    embedding_provider.embed_documents.return_value = [[0.1] * 1536]

    with pytest.raises(
        EmbeddingProcessingError,
        match="unexpected number of embeddings",
    ):
        await embed_chunks(
            chunks=chunks,
            embedding_provider=embedding_provider,
        )


@pytest.mark.asyncio
async def test_embed_chunks_rejects_invalid_embedding_dimensions(
    chunks: tuple[DocumentChunk, ...],
    embedding_provider: AsyncMock,
) -> None:
    embedding_provider.embed_documents.return_value = [
        [0.1] * 1535,
        [0.2] * 1536,
    ]

    with pytest.raises(
        EmbeddingProcessingError,
        match="invalid dimensions",
    ):
        await embed_chunks(
            chunks=chunks,
            embedding_provider=embedding_provider,
        )


@pytest.mark.parametrize(
    "invalid_value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        0.0,
    ],
    ids=["nan", "positive-infinity", "negative-infinity", "zero"],
)
@pytest.mark.asyncio
async def test_embed_chunks_rejects_invalid_embedding_values(
    chunks: tuple[DocumentChunk, ...],
    embedding_provider: AsyncMock,
    invalid_value: float,
) -> None:
    if invalid_value == 0.0:
        invalid_embedding = [0.0] * 1536
    else:
        invalid_embedding = [0.1] * 1536
        invalid_embedding[0] = invalid_value

    embedding_provider.embed_documents.return_value = [
        invalid_embedding,
        [0.2] * 1536,
    ]

    with pytest.raises(
        EmbeddingProcessingError,
        match="invalid embedding vector",
    ):
        await embed_chunks(
            chunks=chunks,
            embedding_provider=embedding_provider,
        )


@pytest.mark.parametrize("invalid_value", [True, False])
@pytest.mark.asyncio
async def test_embed_chunks_rejects_boolean_embedding_values(
    chunks: tuple[DocumentChunk, ...],
    embedding_provider: AsyncMock,
    invalid_value: bool,
) -> None:
    invalid_embedding = [0.1] * 1536
    invalid_embedding[0] = invalid_value

    embedding_provider.embed_documents.return_value = [
        invalid_embedding,
        [0.2] * 1536,
    ]

    with pytest.raises(
        EmbeddingProcessingError,
        match="invalid embedding vector",
    ):
        await embed_chunks(
            chunks=chunks,
            embedding_provider=embedding_provider,
        )


@pytest.mark.asyncio
async def test_embed_chunks_propagates_cancellation(
    chunks: tuple[DocumentChunk, ...],
    embedding_provider: AsyncMock,
) -> None:

    embedding_provider.embed_documents.side_effect = asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await embed_chunks(
            chunks=chunks,
            embedding_provider=embedding_provider,
        )
