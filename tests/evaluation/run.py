"""Run the retrieval evaluation pipeline."""

import asyncio

from knowledge_base_rag.core.config import get_settings
from knowledge_base_rag.embeddings.gemini import GeminiEmbeddingProvider
from knowledge_base_rag.retrieval.repository import SQLAlchemyRetrievalRepository
from knowledge_base_rag.retrieval.service import RetrievalService
from knowledge_base_rag.storage.local import LocalStorage
from tests.evaluation.database import (
    EVALUATION_DATABASE_NAME,
    evaluation_session_factory,
)
from tests.evaluation.dataset import load_dataset
from tests.evaluation.loader import (
    EVALUATION_STORAGE_DIRECTORY,
    load_evaluation_documents,
)
from tests.evaluation.retrieval_runner import (
    load_evaluation_ground_truth,
    run_retrieval_evaluation,
)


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
    finally:
        await provider.close()


if __name__ == "__main__":
    asyncio.run(main())
