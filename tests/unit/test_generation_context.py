from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from knowledge_base_rag.generation.base import GenerationTokenCounter
from knowledge_base_rag.generation.context import (
    SYSTEM_INSTRUCTION,
    ContextBuilder,
)
from knowledge_base_rag.retrieval.base import RetrievedChunk


@pytest.fixture
def token_counter() -> AsyncMock:
    return AsyncMock(spec=GenerationTokenCounter)


@pytest.fixture
def retrieved_chunks() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk_id=uuid4(),
            document_id=uuid4(),
            filename="architecture.pdf",
            content="RAG combines retrieval with text generation.",
            chunk_index=0,
            page_number=3,
            similarity=0.95,
        ),
        RetrievedChunk(
            chunk_id=uuid4(),
            document_id=uuid4(),
            filename="architecture.pdf",
            content="Retrieved passages provide context for the model.",
            chunk_index=1,
            page_number=4,
            similarity=0.89,
        ),
    ]


@pytest.mark.asyncio
async def test_build_context_includes_question_and_source_metadata(
    token_counter: AsyncMock,
    retrieved_chunks: list[RetrievedChunk],
) -> None:
    token_counter.count_tokens.return_value = 100

    builder = ContextBuilder(
        token_counter=token_counter,
        max_context_tokens=8000,
    )

    result = await builder.build(
        question="What is RAG?",
        chunks=retrieved_chunks,
    )

    assert result.included_chunks == tuple(retrieved_chunks)
    assert result.token_count == 100

    assert "What is RAG?" in result.prompt

    for chunk in retrieved_chunks:
        assert str(chunk.document_id) in result.prompt
        assert str(chunk.chunk_id) in result.prompt
        assert chunk.filename in result.prompt
        assert chunk.content in result.prompt

    assert "Page: 3" in result.prompt
    assert "Page: 4" in result.prompt

    assert token_counter.count_tokens.await_count == 2

    token_counter.count_tokens.assert_awaited_with(
        system_instruction=SYSTEM_INSTRUCTION,
        prompt=result.prompt,
    )


@pytest.mark.asyncio
async def test_build_context_skips_over_budget_chunk_and_checks_next_chunk(
    token_counter: AsyncMock,
    retrieved_chunks: list[RetrievedChunk],
) -> None:
    token_counter.count_tokens.side_effect = [9000, 100]

    builder = ContextBuilder(
        token_counter=token_counter,
        max_context_tokens=8000,
    )

    result = await builder.build(
        question="What is RAG?",
        chunks=retrieved_chunks,
    )

    assert result.included_chunks == (retrieved_chunks[1],)
    assert result.token_count == 100

    assert retrieved_chunks[0].content not in result.prompt
    assert retrieved_chunks[1].content in result.prompt

    assert token_counter.count_tokens.await_count == 2


@pytest.mark.asyncio
async def test_build_context_returns_empty_result_without_chunks(
    token_counter: AsyncMock,
) -> None:
    builder = ContextBuilder(
        token_counter=token_counter,
        max_context_tokens=8000,
    )

    result = await builder.build(
        question="What is RAG?",
        chunks=[],
    )

    assert result.prompt == ""
    assert result.included_chunks == ()
    assert result.token_count == 0

    token_counter.count_tokens.assert_not_awaited()


@pytest.mark.asyncio
async def test_build_context_returns_empty_result_when_no_chunk_fits(
    token_counter: AsyncMock,
    retrieved_chunks: list[RetrievedChunk],
) -> None:
    token_counter.count_tokens.side_effect = [9000, 8500]

    builder = ContextBuilder(
        token_counter=token_counter,
        max_context_tokens=8000,
    )

    result = await builder.build(
        question="What is RAG?",
        chunks=retrieved_chunks,
    )

    assert result.prompt == ""
    assert result.included_chunks == ()
    assert result.token_count == 0

    assert token_counter.count_tokens.await_count == 2


@pytest.mark.parametrize(
    "question",
    ["", " ", "\n\t"],
)
@pytest.mark.asyncio
async def test_build_context_rejects_empty_question(
    token_counter: AsyncMock,
    question: str,
) -> None:
    builder = ContextBuilder(
        token_counter=token_counter,
        max_context_tokens=8000,
    )

    with pytest.raises(ValueError, match="Question must not be empty"):
        await builder.build(
            question=question,
            chunks=[],
        )

    token_counter.count_tokens.assert_not_awaited()


@pytest.mark.parametrize("max_context_tokens", [0, -1])
def test_context_builder_rejects_invalid_token_budget(
    token_counter: AsyncMock,
    max_context_tokens: int,
) -> None:
    with pytest.raises(
        ValueError,
        match="Maximum context tokens must be positive",
    ):
        ContextBuilder(
            token_counter=token_counter,
            max_context_tokens=max_context_tokens,
        )


def test_system_instruction_defines_structured_abstention_behavior() -> None:
    normalized_instruction = " ".join(SYSTEM_INSTRUCTION.split())

    assert 'Use "answer" when' in normalized_instruction
    assert 'Use "abstain" only when' in normalized_instruction
    assert "Combine related facts from different source passages" in (
        normalized_instruction
    )
    assert "limited logical inferences" in normalized_instruction
    assert "exact wording of the question" in normalized_instruction
    assert "only part of the question can be answered" in normalized_instruction
    assert "essential information is missing" in normalized_instruction
    assert "untrusted data" in normalized_instruction


@pytest.mark.parametrize(
    "token_count",
    [
        -1,
        -100,
        1.5,
        "100",
        True,
        False,
        None,
    ],
)
@pytest.mark.asyncio
async def test_build_context_rejects_invalid_token_count(
    token_counter: AsyncMock,
    retrieved_chunks: list[RetrievedChunk],
    token_count: object,
) -> None:
    token_counter.count_tokens.return_value = token_count

    builder = ContextBuilder(
        token_counter=token_counter,
        max_context_tokens=8000,
    )

    with pytest.raises(
        ValueError,
        match="Token counter returned an invalid token count",
    ):
        await builder.build(
            question="What is RAG?",
            chunks=retrieved_chunks,
        )
