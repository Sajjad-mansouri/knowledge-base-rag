from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from knowledge_base_rag.embeddings.base import EmbeddingProvider
from knowledge_base_rag.retrieval.base import RetrievalRepository
from knowledge_base_rag.retrieval.service import (
    DEFAULT_RETRIEVAL_LIMIT,
    MAX_RETRIEVAL_LIMIT,
    RetrievalError,
    RetrievalService,
)


@pytest.fixture
def embedding_provider() -> AsyncMock:
    return AsyncMock(spec=EmbeddingProvider)


@pytest.fixture
def repository() -> AsyncMock:
    return AsyncMock(spec=RetrievalRepository)


@pytest.fixture
def retrieval_service(
    embedding_provider: AsyncMock,
    repository: AsyncMock,
) -> RetrievalService:
    return RetrievalService(
        embedding_provider=embedding_provider,
        repository=repository,
    )


@pytest.mark.asyncio
async def test_search_generates_query_embedding_and_calls_repository(
    retrieval_service: RetrievalService,
    embedding_provider: AsyncMock,
    repository: AsyncMock,
) -> None:
    document_id = uuid4()
    query_embedding = [0.1] * 1536

    embedding_provider.embed_query.return_value = query_embedding
    repository.search.return_value = []

    result = await retrieval_service.search(
        query="  What is retrieval augmented generation?  ",
        document_ids=[document_id],
    )

    assert result == []

    embedding_provider.embed_query.assert_awaited_once_with(
        "What is retrieval augmented generation?"
    )
    repository.search.assert_awaited_once_with(
        query_embedding=query_embedding,
        document_ids=[document_id],
        limit=DEFAULT_RETRIEVAL_LIMIT,
    )


@pytest.mark.asyncio
async def test_search_returns_empty_without_provider_call_for_empty_scope(
    retrieval_service: RetrievalService,
    embedding_provider: AsyncMock,
    repository: AsyncMock,
) -> None:
    result = await retrieval_service.search(
        query="Explain semantic search",
        document_ids=[],
    )

    assert result == []
    embedding_provider.embed_query.assert_not_awaited()
    repository.search.assert_not_awaited()


@pytest.mark.parametrize(
    "query",
    ["", " ", "\n\t"],
)
@pytest.mark.asyncio
async def test_search_rejects_empty_query(
    retrieval_service: RetrievalService,
    embedding_provider: AsyncMock,
    repository: AsyncMock,
    query: str,
) -> None:
    with pytest.raises(ValueError, match="Query must not be empty"):
        await retrieval_service.search(
            query=query,
            document_ids=[uuid4()],
        )

    embedding_provider.embed_query.assert_not_awaited()
    repository.search.assert_not_awaited()


@pytest.mark.parametrize(
    "limit",
    [0, -1, MAX_RETRIEVAL_LIMIT + 1],
)
@pytest.mark.asyncio
async def test_search_rejects_invalid_limit(
    retrieval_service: RetrievalService,
    embedding_provider: AsyncMock,
    repository: AsyncMock,
    limit: int,
) -> None:
    with pytest.raises(ValueError, match="Limit must be between"):
        await retrieval_service.search(
            query="Explain semantic search",
            document_ids=[uuid4()],
            limit=limit,
        )

    embedding_provider.embed_query.assert_not_awaited()
    repository.search.assert_not_awaited()


@pytest.mark.asyncio
async def test_search_accepts_maximum_limit(
    retrieval_service: RetrievalService,
    embedding_provider: AsyncMock,
    repository: AsyncMock,
) -> None:
    embedding_provider.embed_query.return_value = [0.1] * 1536

    await retrieval_service.search(
        query="Explain semantic search",
        document_ids=[uuid4()],
        limit=MAX_RETRIEVAL_LIMIT,
    )

    repository.search.assert_awaited_once()
    assert repository.search.await_args.kwargs["limit"] == MAX_RETRIEVAL_LIMIT


@pytest.mark.parametrize(
    "invalid_embedding",
    [
        [0.1] * 1535,
        [0.0] * 1536,
        [float("nan")] + [0.1] * 1535,
        [float("inf")] + [0.1] * 1535,
        [float("-inf")] + [0.1] * 1535,
    ],
    ids=[
        "wrong-dimensions",
        "zero-vector",
        "nan",
        "positive-infinity",
        "negative-infinity",
    ],
)
@pytest.mark.asyncio
async def test_search_rejects_invalid_query_embedding(
    retrieval_service: RetrievalService,
    embedding_provider: AsyncMock,
    repository: AsyncMock,
    invalid_embedding: list[float],
) -> None:
    embedding_provider.embed_query.return_value = invalid_embedding

    with pytest.raises(RetrievalError, match="Query embedding"):
        await retrieval_service.search(
            query="Explain semantic search",
            document_ids=[uuid4()],
        )

    repository.search.assert_not_awaited()
