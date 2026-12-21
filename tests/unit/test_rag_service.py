import asyncio
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from knowledge_base_rag.generation.base import GenerationProvider
from knowledge_base_rag.generation.context import (
    SYSTEM_INSTRUCTION,
    BuiltContext,
    ContextBuilder,
)
from knowledge_base_rag.generation.schemas import (
    GenerationResult,
    RAGResponse,
)
from knowledge_base_rag.generation.service import (
    NO_CONTEXT_ANSWER,
    RAGError,
    RAGService,
)
from knowledge_base_rag.retrieval.base import RetrievedChunk
from knowledge_base_rag.retrieval.service import RetrievalService


@pytest.fixture
def retrieved_chunks() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk_id=uuid4(),
            document_id=uuid4(),
            filename="report.pdf",
            content="First source content.",
            chunk_index=0,
            page_number=1,
            similarity=0.95,
        ),
        RetrievedChunk(
            chunk_id=uuid4(),
            document_id=uuid4(),
            filename="report.pdf",
            content="Second source content.",
            chunk_index=1,
            page_number=2,
            similarity=0.88,
        ),
    ]


@pytest.fixture
def retrieval_service() -> AsyncMock:
    return AsyncMock(spec=RetrievalService)


@pytest.fixture
def context_builder() -> AsyncMock:
    return AsyncMock(spec=ContextBuilder)


@pytest.fixture
def generation_provider() -> AsyncMock:
    return AsyncMock(spec=GenerationProvider)


@pytest.fixture
def rag_service(
    retrieval_service: AsyncMock,
    context_builder: AsyncMock,
    generation_provider: AsyncMock,
) -> RAGService:
    return RAGService(
        retrieval_service=retrieval_service,
        context_builder=context_builder,
        generation_provider=generation_provider,
    )


@pytest.mark.asyncio
async def test_answer_generates_response_with_included_sources(
    rag_service: RAGService,
    retrieval_service: AsyncMock,
    context_builder: AsyncMock,
    generation_provider: AsyncMock,
    retrieved_chunks: list[RetrievedChunk],
) -> None:
    document_ids = [uuid4(), uuid4()]
    included_chunks = (retrieved_chunks[0],)

    retrieval_service.search.return_value = retrieved_chunks
    context_builder.build.return_value = BuiltContext(
        prompt="Question and source context.",
        included_chunks=included_chunks,
        token_count=120,
    )
    generation_provider.generate.return_value = GenerationResult(
        answer="The document describes the method.",
        behavior="answer",
    )

    response = await rag_service.answer(
        question="  What does the document describe?  ",
        document_ids=document_ids,
    )

    assert isinstance(response, RAGResponse)
    assert response.answer == "The document describes the method."
    assert response.behavior == "answer"
    assert len(response.sources) == 1

    source = response.sources[0]
    chunk = retrieved_chunks[0]

    assert source.chunk_id == chunk.chunk_id
    assert source.document_id == chunk.document_id
    assert source.filename == chunk.filename
    assert source.chunk_index == chunk.chunk_index
    assert source.page_number == chunk.page_number
    assert source.similarity == chunk.similarity

    retrieval_service.search.assert_awaited_once_with(
        query="What does the document describe?",
        document_ids=document_ids,
    )
    context_builder.build.assert_awaited_once_with(
        question="What does the document describe?",
        chunks=retrieved_chunks,
    )
    generation_provider.generate.assert_awaited_once_with(
        system_instruction=SYSTEM_INSTRUCTION,
        prompt="Question and source context.",
    )


@pytest.mark.asyncio
async def test_answer_returns_controlled_response_when_retrieval_is_empty(
    rag_service: RAGService,
    retrieval_service: AsyncMock,
    context_builder: AsyncMock,
    generation_provider: AsyncMock,
) -> None:
    retrieval_service.search.return_value = []

    response = await rag_service.answer(
        question="What does the document describe?",
        document_ids=[uuid4()],
    )

    assert response.answer == NO_CONTEXT_ANSWER
    assert response.behavior == "abstain"
    assert response.sources == ()

    context_builder.build.assert_not_awaited()
    generation_provider.generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_answer_skips_generation_when_no_chunks_fit_context(
    rag_service: RAGService,
    retrieval_service: AsyncMock,
    context_builder: AsyncMock,
    generation_provider: AsyncMock,
    retrieved_chunks: list[RetrievedChunk],
) -> None:
    retrieval_service.search.return_value = retrieved_chunks
    context_builder.build.return_value = BuiltContext(
        prompt="",
        included_chunks=(),
        token_count=0,
    )

    response = await rag_service.answer(
        question="What does the document describe?",
        document_ids=[uuid4()],
    )

    assert response.answer == NO_CONTEXT_ANSWER
    assert response.behavior == "abstain"
    assert response.sources == ()

    generation_provider.generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_answer_rejects_empty_question(
    rag_service: RAGService,
    retrieval_service: AsyncMock,
) -> None:
    with pytest.raises(ValueError, match="Question must not be empty"):
        await rag_service.answer(
            question="   ",
            document_ids=[uuid4()],
        )

    retrieval_service.search.assert_not_awaited()


@pytest.mark.asyncio
async def test_answer_wraps_retrieval_errors(
    rag_service: RAGService,
    retrieval_service: AsyncMock,
    context_builder: AsyncMock,
    generation_provider: AsyncMock,
) -> None:
    retrieval_service.search.side_effect = RuntimeError("Database failure")

    with pytest.raises(RAGError, match="Document retrieval failed"):
        await rag_service.answer(
            question="What does the document describe?",
            document_ids=[uuid4()],
        )

    context_builder.build.assert_not_awaited()
    generation_provider.generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_answer_wraps_context_construction_errors(
    rag_service: RAGService,
    retrieval_service: AsyncMock,
    context_builder: AsyncMock,
    generation_provider: AsyncMock,
    retrieved_chunks: list[RetrievedChunk],
) -> None:
    retrieval_service.search.return_value = retrieved_chunks
    context_builder.build.side_effect = RuntimeError("Token counting failed")

    with pytest.raises(RAGError, match="Context construction failed"):
        await rag_service.answer(
            question="What does the document describe?",
            document_ids=[uuid4()],
        )

    generation_provider.generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_answer_wraps_generation_errors(
    rag_service: RAGService,
    retrieval_service: AsyncMock,
    context_builder: AsyncMock,
    generation_provider: AsyncMock,
    retrieved_chunks: list[RetrievedChunk],
) -> None:
    retrieval_service.search.return_value = retrieved_chunks
    context_builder.build.return_value = BuiltContext(
        prompt="Question and source context.",
        included_chunks=tuple(retrieved_chunks),
        token_count=120,
    )
    generation_provider.generate.side_effect = RuntimeError("Gemini failure")

    with pytest.raises(RAGError, match="Answer generation failed"):
        await rag_service.answer(
            question="What does the document describe?",
            document_ids=[uuid4()],
        )


@pytest.mark.parametrize(
    "stage",
    ["retrieval", "context", "generation"],
)
@pytest.mark.asyncio
async def test_answer_propagates_cancellation(
    rag_service: RAGService,
    retrieval_service: AsyncMock,
    context_builder: AsyncMock,
    generation_provider: AsyncMock,
    retrieved_chunks: list[RetrievedChunk],
    stage: str,
) -> None:
    if stage == "retrieval":
        retrieval_service.search.side_effect = asyncio.CancelledError
    else:
        retrieval_service.search.return_value = retrieved_chunks

    if stage == "context":
        context_builder.build.side_effect = asyncio.CancelledError
    elif stage == "generation":
        context_builder.build.return_value = BuiltContext(
            prompt="Question and source context.",
            included_chunks=tuple(retrieved_chunks),
            token_count=120,
        )

    if stage == "generation":
        generation_provider.generate.side_effect = asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await rag_service.answer(
            question="What does the document describe?",
            document_ids=[uuid4()],
        )

    if stage == "retrieval":
        context_builder.build.assert_not_awaited()
        generation_provider.generate.assert_not_awaited()
    elif stage == "context":
        generation_provider.generate.assert_not_awaited()
