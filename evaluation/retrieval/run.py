"""Run the retrieval evaluation pipeline."""

import asyncio

from evaluation.common.database import (
    EVALUATION_DATABASE_NAME,
    evaluation_session_factory,
)
from evaluation.common.dataset import load_dataset
from evaluation.common.loader import (
    EVALUATION_STORAGE_DIRECTORY,
    load_evaluation_documents,
)
from evaluation.retrieval.reporting import format_question_results
from evaluation.retrieval.runner import (
    load_evaluation_ground_truth,
    run_retrieval_evaluation,
)
from knowledge_base_rag.core.config import get_settings
from knowledge_base_rag.embeddings.gemini import GeminiEmbeddingProvider
from knowledge_base_rag.retrieval.repository import SQLAlchemyRetrievalRepository
from knowledge_base_rag.retrieval.service import RetrievalService
from knowledge_base_rag.storage.local import LocalStorage


async def main() -> None:
    """Run the complete retrieval evaluation."""

    settings = get_settings()
    storage = LocalStorage(root=EVALUATION_STORAGE_DIRECTORY)
    provider = GeminiEmbeddingProvider()

    try:
        async with evaluation_session_factory(settings) as session_factory:
            async with session_factory() as session:
                documents = await load_evaluation_documents(
                    session=session,
                    storage=storage,
                    embedding_provider=provider,
                )

                dataset = load_dataset()

                ground_truth = await load_evaluation_ground_truth(
                    session=session,
                    storage=storage,
                    documents=documents,
                )

                retrieval_service = RetrievalService(
                    embedding_provider=provider,
                    repository=SQLAlchemyRetrievalRepository(session),
                )

                summary = await run_retrieval_evaluation(
                    retrieval_service=retrieval_service,
                    dataset=dataset,
                    documents=documents,
                    ground_truth=ground_truth,
                )

                print(f"Evaluation database: {EVALUATION_DATABASE_NAME}")
                print(f"Loaded evaluation documents: {len(documents)}")
                print(f"Evaluated questions: {summary.evaluated_questions}")
                print(f"Total questions: {summary.total_questions}")
                print(f"Direct questions: {summary.direct_questions}")
                print(f"Multi-hop questions: {summary.multi_hop_questions}")
                print(f"Unanswerable questions: {summary.unanswerable_questions}")

                print("\nRetrieval Metrics:")
                print(f"Mean Recall@K: {summary.mean_recall_at_k:.4f}")
                print(f"Mean Precision@K: {summary.mean_precision_at_k:.4f}")
                print(f"Mean MRR: {summary.mean_reciprocal_rank:.4f}")
                print(f"Mean Hit Rate@K: {summary.mean_hit_rate_at_k:.4f}")
                print(
                    f"Mean Section Coverage@K: {summary.mean_section_coverage_at_k:.4f}"
                )
                print(format_question_results(summary.question_results))
    finally:
        await provider.close()


if __name__ == "__main__":
    asyncio.run(main())
