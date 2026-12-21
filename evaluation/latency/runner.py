import asyncio
from collections.abc import Sequence
from datetime import UTC, datetime
from time import perf_counter
from uuid import UUID

from evaluation.common.dataset import EvaluationQuestion
from evaluation.latency.aggregation import aggregate_latency_results
from evaluation.latency.instrumentation import (
    LatencyMeasurements,
    TimedContextBuilder,
    TimedGenerationProvider,
    TimedRetrievalService,
)
from evaluation.latency.results import (
    LatencyEvaluationSummary,
    LatencyQuestionResult,
)
from knowledge_base_rag.generation.base import GenerationProvider
from knowledge_base_rag.generation.context import ContextBuilder
from knowledge_base_rag.generation.service import RAGService
from knowledge_base_rag.retrieval.service import RetrievalService


async def run_latency_evaluation(
    *,
    questions: Sequence[EvaluationQuestion],
    document_ids: Sequence[UUID],
    retrieval_service: RetrievalService,
    context_builder: ContextBuilder,
    generation_provider: GenerationProvider,
    request_interval_seconds: float = 5.0,
) -> LatencyEvaluationSummary:
    """Measure RAG pipeline latency for an evaluation dataset."""

    if request_interval_seconds < 0:
        raise ValueError("Request interval must not be negative.")

    started_at = datetime.now(UTC)
    question_results: list[LatencyQuestionResult] = []

    for index, question in enumerate(questions):
        if index > 0 and request_interval_seconds:
            await asyncio.sleep(request_interval_seconds)

        measurements = LatencyMeasurements()

        timed_retrieval_service = TimedRetrievalService(
            retrieval_service,
            measurements,
        )
        timed_context_builder = TimedContextBuilder(
            context_builder,
            measurements,
        )
        timed_generation_provider = TimedGenerationProvider(
            generation_provider,
            measurements,
        )

        rag_service = RAGService(
            retrieval_service=timed_retrieval_service,
            context_builder=timed_context_builder,
            generation_provider=timed_generation_provider,
        )

        end_to_end_started_at = perf_counter()

        try:
            response = await rag_service.answer(
                question=question.question,
                document_ids=document_ids,
            )
        except Exception:
            question_results.append(
                LatencyQuestionResult(
                    question_id=question.id,
                    status="failed",
                    retrieval_ms=measurements.retrieval_ms,
                    context_building_ms=measurements.context_building_ms,
                    generation_ms=measurements.generation_ms,
                    end_to_end_ms=(perf_counter() - end_to_end_started_at) * 1000,
                    actual_behavior=None,
                )
            )
        else:
            question_results.append(
                LatencyQuestionResult(
                    question_id=question.id,
                    status="success",
                    retrieval_ms=measurements.retrieval_ms,
                    context_building_ms=measurements.context_building_ms,
                    generation_ms=measurements.generation_ms,
                    end_to_end_ms=(perf_counter() - end_to_end_started_at) * 1000,
                    actual_behavior=response.behavior,
                )
            )

    completed_at = datetime.now(UTC)
    results = tuple(question_results)
    statistics = aggregate_latency_results(results)

    return LatencyEvaluationSummary(
        started_at=started_at,
        completed_at=completed_at,
        total_questions=len(results),
        successful_questions=sum(result.status == "success" for result in results),
        failed_questions=sum(result.status == "failed" for result in results),
        retrieval=statistics["retrieval"],
        context_building=statistics["context_building"],
        generation=statistics["generation"],
        end_to_end=statistics["end_to_end"],
        question_results=results,
    )
