"""Run the RAG pipeline latency evaluation."""

import asyncio

from evaluation.common.database import (
    EVALUATION_DATABASE_NAME,
    evaluation_session_factory,
)
from evaluation.common.dataset import load_dataset
from evaluation.common.loader import (
    EVALUATION_STORAGE_DIRECTORY,
    RESULTS_DIRECTORY,
    load_evaluation_documents,
)
from evaluation.latency.result_storage import save_latency_results
from evaluation.latency.results import LatencyStatistics
from evaluation.latency.runner import run_latency_evaluation
from knowledge_base_rag.core.config import get_settings
from knowledge_base_rag.embeddings.gemini import GeminiEmbeddingProvider
from knowledge_base_rag.generation.context import ContextBuilder
from knowledge_base_rag.generation.gemini import GeminiGenerationProvider
from knowledge_base_rag.retrieval.repository import SQLAlchemyRetrievalRepository
from knowledge_base_rag.retrieval.service import RetrievalService
from knowledge_base_rag.storage.local import LocalStorage


def _print_stage_statistics(
    stage_name: str,
    statistics: LatencyStatistics,
) -> None:
    """Print latency statistics for one pipeline stage."""

    print(f"\n{stage_name}:")
    print(f"  Samples: {statistics.sample_count}")

    if statistics.sample_count == 0:
        print("  No measurements available.")
        return

    print(f"  Mean:   {statistics.mean_ms:.2f} ms")
    print(f"  Median: {statistics.median_ms:.2f} ms")
    print(f"  P95:    {statistics.p95_ms:.2f} ms")
    print(f"  P99:    {statistics.p99_ms:.2f} ms")


async def main() -> None:
    """Run latency evaluation against the evaluation database."""

    settings = get_settings()
    storage = LocalStorage(root=EVALUATION_STORAGE_DIRECTORY)

    embedding_provider = GeminiEmbeddingProvider()

    try:
        generation_provider = GeminiGenerationProvider()

        try:
            dataset = load_dataset()

            async with evaluation_session_factory(settings) as session_factory:
                async with session_factory() as session:
                    documents = await load_evaluation_documents(
                        session=session,
                        storage=storage,
                        embedding_provider=embedding_provider,
                    )

                    retrieval_service = RetrievalService(
                        embedding_provider=embedding_provider,
                        repository=SQLAlchemyRetrievalRepository(session),
                    )

                    context_builder = ContextBuilder(
                        token_counter=generation_provider,
                        max_context_tokens=settings.rag_max_context_tokens,
                    )

                    document_ids = tuple(document.id for document in documents)

                    summary = await run_latency_evaluation(
                        questions=dataset.questions,
                        document_ids=document_ids,
                        retrieval_service=retrieval_service,
                        context_builder=context_builder,
                        generation_provider=generation_provider,
                    )

                    results_path = RESULTS_DIRECTORY / "latency.json"
                    save_latency_results(results_path, summary)

                    print(f"Evaluation database: {EVALUATION_DATABASE_NAME}")
                    print(f"Loaded evaluation documents: {len(documents)}")
                    print(f"Total questions: {summary.total_questions}")
                    print(f"Successful questions: {summary.successful_questions}")
                    print(f"Failed questions: {summary.failed_questions}")
                    print(f"Started at: {summary.started_at.isoformat()}")
                    print(f"Completed at: {summary.completed_at.isoformat()}")
                    print(f"Results saved to: {results_path}")

                    print("\nLatency Statistics:")
                    _print_stage_statistics(
                        "Retrieval",
                        summary.retrieval,
                    )
                    _print_stage_statistics(
                        "Context Building",
                        summary.context_building,
                    )
                    _print_stage_statistics(
                        "Generation",
                        summary.generation,
                    )
                    _print_stage_statistics(
                        "End-to-End",
                        summary.end_to_end,
                    )
        finally:
            await generation_provider.close()
    finally:
        await embedding_provider.close()


if __name__ == "__main__":
    asyncio.run(main())
