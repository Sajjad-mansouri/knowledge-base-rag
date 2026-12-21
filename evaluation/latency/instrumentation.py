from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter
from uuid import UUID

from knowledge_base_rag.generation.base import GenerationProvider
from knowledge_base_rag.generation.context import BuiltContext, ContextBuilder
from knowledge_base_rag.generation.schemas import GenerationResult
from knowledge_base_rag.retrieval.base import RetrievedChunk
from knowledge_base_rag.retrieval.service import RetrievalService


@dataclass(slots=True)
class LatencyMeasurements:
    """Store stage-level latency measurements for one question."""

    retrieval_ms: float | None = None
    context_building_ms: float | None = None
    generation_ms: float | None = None


class TimedRetrievalService:
    """Measure retrieval execution time."""

    def __init__(
        self,
        service: RetrievalService,
        measurements: LatencyMeasurements,
    ) -> None:
        self._service = service
        self._measurements = measurements

    async def search(
        self,
        query: str,
        document_ids: Sequence[UUID],
        limit: int = 5,
    ) -> list[RetrievedChunk]:
        started_at = perf_counter()

        try:
            return await self._service.search(
                query=query,
                document_ids=document_ids,
                limit=limit,
            )
        finally:
            self._measurements.retrieval_ms = (perf_counter() - started_at) * 1000


class TimedContextBuilder:
    """Measure context construction execution time."""

    def __init__(
        self,
        builder: ContextBuilder,
        measurements: LatencyMeasurements,
    ) -> None:
        self._builder = builder
        self._measurements = measurements

    async def build(
        self,
        *,
        question: str,
        chunks: list[RetrievedChunk],
    ) -> BuiltContext:
        started_at = perf_counter()

        try:
            return await self._builder.build(
                question=question,
                chunks=chunks,
            )
        finally:
            self._measurements.context_building_ms = (
                perf_counter() - started_at
            ) * 1000


class TimedGenerationProvider:
    """Measure answer generation execution time."""

    def __init__(
        self,
        provider: GenerationProvider,
        measurements: LatencyMeasurements,
    ) -> None:
        self._provider = provider
        self._measurements = measurements

    async def generate(
        self,
        *,
        system_instruction: str,
        prompt: str,
    ) -> GenerationResult:
        started_at = perf_counter()

        try:
            return await self._provider.generate(
                system_instruction=system_instruction,
                prompt=prompt,
            )
        finally:
            self._measurements.generation_ms = (perf_counter() - started_at) * 1000
