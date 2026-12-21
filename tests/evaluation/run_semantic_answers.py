"""Run semantic evaluation on persisted answer results."""

import asyncio
from datetime import UTC, datetime

from tests.evaluation.answer_dataset import (
    load_answer_dataset,
    validate_answer_dataset_references,
)
from tests.evaluation.answer_result_storage import load_answer_results
from tests.evaluation.dataset import load_dataset
from tests.evaluation.loader import RESULTS_DIRECTORY
from tests.evaluation.semantic_answer_checkpoint import SemanticAnswerCheckpoint
from tests.evaluation.semantic_answer_judge import GeminiSemanticAnswerJudge
from tests.evaluation.semantic_answer_result_storage import (
    load_semantic_answer_checkpoint,
    save_semantic_answer_checkpoint,
    save_semantic_answer_results,
)
from tests.evaluation.semantic_answer_runner import evaluate_semantic_answers


async def main() -> None:
    """Run resumable semantic evaluation on persisted answer results."""

    retrieval_dataset = load_dataset()
    answer_dataset = load_answer_dataset()

    validate_answer_dataset_references(
        answer_dataset=answer_dataset,
        retrieval_dataset=retrieval_dataset,
    )

    answer_results_path = RESULTS_DIRECTORY / "answers.json"
    answer_summary = load_answer_results(answer_results_path)

    checkpoint_path = RESULTS_DIRECTORY / "semantic_answers.checkpoint.json"
    results_path = RESULTS_DIRECTORY / "semantic_answers.json"

    if checkpoint_path.exists():
        checkpoint = load_semantic_answer_checkpoint(checkpoint_path)
        print(f"Resuming from checkpoint: {checkpoint_path}")
    else:
        checkpoint = SemanticAnswerCheckpoint(completed_results=())
        print("Starting a new semantic evaluation.")

    judge = GeminiSemanticAnswerJudge()

    try:
        summary = await evaluate_semantic_answers(
            answer_summary=answer_summary,
            answer_dataset=answer_dataset,
            retrieval_dataset=retrieval_dataset,
            judge=judge,
            evaluated_at=datetime.now(UTC),
            completed_results=checkpoint.completed_results,
            checkpoint_callback=lambda completed: save_semantic_answer_checkpoint(
                checkpoint_path,
                SemanticAnswerCheckpoint(completed_results=completed),
            ),
        )

        save_semantic_answer_results(results_path, summary)
        checkpoint_path.unlink(missing_ok=True)

        print(f"Loaded answer results: {answer_results_path}")
        print(f"Total questions: {summary.total_questions}")
        print(f"Evaluated at: {summary.evaluated_at.isoformat()}")
        print(f"Answerable questions: {summary.answerable_questions}")
        print(f"Abstention questions: {summary.abstention_questions}")
        print(f"Results saved to: {results_path}")

        print("\nSemantic Answer Metrics:")
        print(f"Mean Semantic Score: {summary.mean_semantic_score:.4f}")
        print(f"Supported Facts: {summary.supported_facts}")
        print(f"Not Supported Facts: {summary.not_supported_facts}")
        print(f"Uncertain Facts: {summary.uncertain_facts}")
    finally:
        await judge.close()


if __name__ == "__main__":
    asyncio.run(main())
