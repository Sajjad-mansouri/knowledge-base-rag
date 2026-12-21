from uuid import uuid4

import pytest

from evaluation.common.dataset import EvaluationQuestion
from evaluation.latency.runner import run_latency_evaluation
from knowledge_base_rag.generation.context import BuiltContext
from knowledge_base_rag.generation.schemas import GenerationResult
from knowledge_base_rag.retrieval.base import RetrievedChunk


def _question(question_id: str = "db_001") -> EvaluationQuestion:
    return EvaluationQuestion(
        id=question_id,
        question="What are ACID properties?",
        question_type="direct",
        expected_sections=("ACID properties",),
        expected_documents=("database_transactions.md",),
    )


def _chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid4(),
        document_id=uuid4(),
        filename="database_transactions.docx",
        content="ACID properties describe transaction guarantees.",
        chunk_index=0,
        page_number=1,
        similarity=0.9,
    )


class FakeRetrievalService:
    def __init__(
        self,
        *,
        chunks: list[RetrievedChunk] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.chunks = chunks if chunks is not None else []
        self.error = error

    async def search(self, **kwargs) -> list[RetrievedChunk]:
        if self.error is not None:
            raise self.error

        return self.chunks


class FakeContextBuilder:
    async def build(self, **kwargs) -> BuiltContext:
        return BuiltContext(
            prompt="Question and context.",
            included_chunks=tuple(kwargs["chunks"]),
            token_count=100,
        )


class FakeGenerationProvider:
    def __init__(
        self,
        *,
        error: Exception | None = None,
    ) -> None:
        self.error = error

    async def generate(self, **kwargs) -> GenerationResult:
        if self.error is not None:
            raise self.error

        return GenerationResult(
            answer=(
                "ACID properties are atomicity, consistency, isolation, and durability."
            ),
            behavior="answer",
        )


@pytest.mark.asyncio
async def test_runs_successful_latency_evaluation() -> None:
    chunk = _chunk()

    summary = await run_latency_evaluation(
        questions=(_question(),),
        document_ids=(chunk.document_id,),
        retrieval_service=FakeRetrievalService(chunks=[chunk]),
        context_builder=FakeContextBuilder(),
        generation_provider=FakeGenerationProvider(),
        request_interval_seconds=0,
    )

    assert summary.total_questions == 1
    assert summary.successful_questions == 1
    assert summary.failed_questions == 0

    result = summary.question_results[0]

    assert result.question_id == "db_001"
    assert result.status == "success"
    assert result.actual_behavior == "answer"
    assert result.retrieval_ms is not None
    assert result.context_building_ms is not None
    assert result.generation_ms is not None
    assert result.end_to_end_ms > 0


@pytest.mark.asyncio
async def test_records_abstention_without_executing_later_stages() -> None:
    summary = await run_latency_evaluation(
        questions=(_question(),),
        document_ids=(uuid4(),),
        retrieval_service=FakeRetrievalService(),
        context_builder=FakeContextBuilder(),
        generation_provider=FakeGenerationProvider(),
        request_interval_seconds=0,
    )

    result = summary.question_results[0]

    assert result.status == "success"
    assert result.actual_behavior == "abstain"
    assert result.retrieval_ms is not None
    assert result.context_building_ms is None
    assert result.generation_ms is None


@pytest.mark.asyncio
async def test_records_retrieval_failure() -> None:
    summary = await run_latency_evaluation(
        questions=(_question(),),
        document_ids=(uuid4(),),
        retrieval_service=FakeRetrievalService(
            error=RuntimeError("Retrieval failed."),
        ),
        context_builder=FakeContextBuilder(),
        generation_provider=FakeGenerationProvider(),
        request_interval_seconds=0,
    )

    result = summary.question_results[0]

    assert result.status == "failed"
    assert result.actual_behavior is None
    assert result.retrieval_ms is not None
    assert result.context_building_ms is None
    assert result.generation_ms is None

    assert summary.successful_questions == 0
    assert summary.failed_questions == 1


@pytest.mark.asyncio
async def test_continues_after_a_failed_question() -> None:
    chunk = _chunk()

    class SequentialRetrievalService:
        def __init__(self) -> None:
            self.calls = 0

        async def search(self, **kwargs) -> list[RetrievedChunk]:
            self.calls += 1

            if self.calls == 1:
                raise RuntimeError("First request failed.")

            return [chunk]

    summary = await run_latency_evaluation(
        questions=(
            _question("db_001"),
            _question("db_002"),
        ),
        document_ids=(chunk.document_id,),
        retrieval_service=SequentialRetrievalService(),
        context_builder=FakeContextBuilder(),
        generation_provider=FakeGenerationProvider(),
        request_interval_seconds=0,
    )

    assert summary.total_questions == 2
    assert summary.failed_questions == 1
    assert summary.successful_questions == 1

    assert summary.question_results[0].status == "failed"
    assert summary.question_results[1].status == "success"
