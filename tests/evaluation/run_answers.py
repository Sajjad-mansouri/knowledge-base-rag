"""Run the answer evaluation pipeline."""

import asyncio
from datetime import UTC, datetime

from knowledge_base_rag.core.config import get_settings
from knowledge_base_rag.embeddings.gemini import GeminiEmbeddingProvider
from knowledge_base_rag.generation.context import ContextBuilder
from knowledge_base_rag.generation.gemini import GeminiGenerationProvider
from knowledge_base_rag.generation.service import RAGService
from knowledge_base_rag.retrieval.repository import SQLAlchemyRetrievalRepository
from knowledge_base_rag.retrieval.service import RetrievalService
from knowledge_base_rag.storage.local import LocalStorage
from tests.evaluation.answer_aggregation import aggregate_answer_results
from tests.evaluation.answer_dataset import (
    load_answer_dataset,
    validate_answer_dataset_references,
)
from tests.evaluation.answer_reporting import format_answer_question_results
from tests.evaluation.answer_result_storage import save_answer_results
from tests.evaluation.answer_runner import evaluate_answer
from tests.evaluation.database import (
    EVALUATION_DATABASE_NAME,
    evaluation_session_factory,
)
from tests.evaluation.dataset import load_dataset
from tests.evaluation.loader import (
    EVALUATION_STORAGE_DIRECTORY,
    RESULTS_DIRECTORY,
    load_evaluation_documents,
)


async def main() -> None:
    """Run the complete answer evaluation."""

    settings = get_settings()
    storage = LocalStorage(root=EVALUATION_STORAGE_DIRECTORY)

    embedding_provider = GeminiEmbeddingProvider()

    try:
        generation_provider = GeminiGenerationProvider()
        try:
            retrieval_dataset = load_dataset()
            answer_dataset = load_answer_dataset()

            validate_answer_dataset_references(
                answer_dataset=answer_dataset,
                retrieval_dataset=retrieval_dataset,
            )

            questions_by_id = {
                question.id: question for question in retrieval_dataset.questions
            }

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

                    rag_service = RAGService(
                        retrieval_service=retrieval_service,
                        context_builder=context_builder,
                        generation_provider=generation_provider,
                    )

                    document_ids = tuple(document.id for document in documents)
                    results = []

                    for case in answer_dataset.answers:
                        if results:
                            await asyncio.sleep(5)

                        question = questions_by_id[case.question_id]

                        response = await rag_service.answer(
                            question=question.question,
                            document_ids=document_ids,
                        )

                        results.append(evaluate_answer(case, response))

                    summary = aggregate_answer_results(
                        tuple(results),
                        evaluated_at=datetime.now(UTC),
                    )

                    results_path = RESULTS_DIRECTORY / "answers.json"
                    save_answer_results(results_path, summary)

                    print(f"Evaluation database: {EVALUATION_DATABASE_NAME}")
                    print(f"Loaded evaluation documents: {len(documents)}")
                    print(f"Total questions: {summary.total_questions}")
                    print(f"Evaluated at: {summary.evaluated_at.isoformat()}")
                    print(f"Answerable questions: {summary.answerable_questions}")
                    print(f"Abstention questions: {summary.abstention_questions}")
                    print(f"Results saved to: {results_path}")

                    print("\nAnswer Metrics:")
                    print(f"Behavior Accuracy: {summary.behavior_accuracy:.4f}")
                    print(f"Mean Correctness: {summary.mean_correctness:.4f}")
                    print(
                        "Mean Source Document Accuracy: "
                        f"{summary.mean_source_document_accuracy:.4f}"
                    )
                    print(f"Abstention Accuracy: {summary.abstention_accuracy:.4f}")

                    print(format_answer_question_results(summary.question_results))
        finally:
            await generation_provider.close()
    finally:
        await embedding_provider.close()


if __name__ == "__main__":
    asyncio.run(main())
