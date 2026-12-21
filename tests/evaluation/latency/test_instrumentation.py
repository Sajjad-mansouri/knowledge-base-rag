from collections.abc import Sequence
from uuid import uuid4

import pytest

import evaluation.latency.instrumentation as instrumentation
from evaluation.latency.instrumentation import (
    LatencyMeasurements,
    TimedContextBuilder,
    TimedGenerationProvider,
    TimedRetrievalService,
)
from knowledge_base_rag.generation.context import BuiltContext
from knowledge_base_rag.generation.schemas import GenerationResult
from knowledge_base_rag.retrieval.base import RetrievedChunk


def _chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid4(),
        document_id=uuid4(),
        filename="database_transactions.docx",
        content="Transaction content.",
        chunk_index=0,
        page_number=1,
        similarity=0.9,
    )


class FakeRetrievalService:
    def __init__(
        self,
        *,
        result: list[RetrievedChunk] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.result = result if result is not None else []
        self.error = error

    async def search(
        self,
        query: str,
        document_ids: Sequence,
        limit: int = 5,
    ) -> list[RetrievedChunk]:
        if self.error is not None:
            raise self.error

        return self.result


class FakeContextBuilder:
    def __init__(
        self,
        *,
        result: BuiltContext | None = None,
        error: Exception | None = None,
    ) -> None:
        self.result = result
        self.error = error

    async def build(
        self,
        *,
        question: str,
        chunks: list[RetrievedChunk],
    ) -> BuiltContext:
        if self.error is not None:
            raise self.error

        assert self.result is not None
        return self.result


class FakeGenerationProvider:
    def __init__(
        self,
        *,
        result: GenerationResult | None = None,
        error: Exception | None = None,
    ) -> None:
        self.result = result
        self.error = error

    async def generate(
        self,
        *,
        system_instruction: str,
        prompt: str,
    ) -> GenerationResult:
        if self.error is not None:
            raise self.error

        assert self.result is not None
        return self.result


def _set_clock(
    monkeypatch: pytest.MonkeyPatch,
    start: float = 10.0,
    end: float = 10.125,
) -> None:
    values = iter((start, end))
    monkeypatch.setattr(instrumentation, "perf_counter", lambda: next(values))


@pytest.mark.asyncio
async def test_timed_retrieval_service_records_elapsed_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_clock(monkeypatch)
    chunk = _chunk()
    measurements = LatencyMeasurements()
    service = TimedRetrievalService(
        FakeRetrievalService(result=[chunk]),
        measurements,
    )

    result = await service.search(
        query="What are ACID properties?",
        document_ids=[chunk.document_id],
    )

    assert result == [chunk]
    assert measurements.retrieval_ms == pytest.approx(125.0)


@pytest.mark.asyncio
async def test_timed_retrieval_service_records_time_on_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_clock(monkeypatch)
    measurements = LatencyMeasurements()
    service = TimedRetrievalService(
        FakeRetrievalService(error=RuntimeError("Retrieval failed.")),
        measurements,
    )

    with pytest.raises(RuntimeError, match="Retrieval failed."):
        await service.search(query="question", document_ids=[uuid4()])

    assert measurements.retrieval_ms == pytest.approx(125.0)


@pytest.mark.asyncio
async def test_timed_context_builder_records_elapsed_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_clock(monkeypatch)
    chunk = _chunk()
    result = BuiltContext(
        prompt="Question and source context.",
        included_chunks=(chunk,),
        token_count=100,
    )
    measurements = LatencyMeasurements()
    builder = TimedContextBuilder(
        FakeContextBuilder(result=result),
        measurements,
    )

    built_context = await builder.build(
        question="What are ACID properties?",
        chunks=[chunk],
    )

    assert built_context == result
    assert measurements.context_building_ms == pytest.approx(125.0)


@pytest.mark.asyncio
async def test_timed_context_builder_records_time_on_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_clock(monkeypatch)
    measurements = LatencyMeasurements()
    builder = TimedContextBuilder(
        FakeContextBuilder(error=RuntimeError("Context failed.")),
        measurements,
    )

    with pytest.raises(RuntimeError, match="Context failed."):
        await builder.build(question="question", chunks=[_chunk()])

    assert measurements.context_building_ms == pytest.approx(125.0)


@pytest.mark.asyncio
async def test_timed_generation_provider_records_elapsed_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_clock(monkeypatch)
    result = GenerationResult(
        answer="A transaction is atomic.",
        behavior="answer",
    )
    measurements = LatencyMeasurements()
    provider = TimedGenerationProvider(
        FakeGenerationProvider(result=result),
        measurements,
    )

    generation_result = await provider.generate(
        system_instruction="System instruction.",
        prompt="Question and context.",
    )

    assert generation_result == result
    assert measurements.generation_ms == pytest.approx(125.0)


@pytest.mark.asyncio
async def test_timed_generation_provider_records_time_on_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_clock(monkeypatch)
    measurements = LatencyMeasurements()
    provider = TimedGenerationProvider(
        FakeGenerationProvider(error=RuntimeError("Generation failed.")),
        measurements,
    )

    with pytest.raises(RuntimeError, match="Generation failed."):
        await provider.generate(
            system_instruction="System instruction.",
            prompt="Question and context.",
        )

    assert measurements.generation_ms == pytest.approx(125.0)


def test_unexecuted_stages_remain_unset() -> None:
    measurements = LatencyMeasurements()

    assert measurements.retrieval_ms is None
    assert measurements.context_building_ms is None
    assert measurements.generation_ms is None
