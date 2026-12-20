"""Report persisted answer evaluation results."""

from tests.evaluation.answer_reporting import format_answer_question_results
from tests.evaluation.answer_result_storage import load_answer_results
from tests.evaluation.loader import RESULTS_DIRECTORY


def main() -> None:
    """Load and report persisted answer evaluation results."""

    results_path = RESULTS_DIRECTORY / "answers.json"
    summary = load_answer_results(results_path)

    print(f"Results loaded from: {results_path}")
    print(f"Evaluated at: {summary.evaluated_at.isoformat()}")
    print(f"Total questions: {summary.total_questions}")
    print(f"Answerable questions: {summary.answerable_questions}")
    print(f"Abstention questions: {summary.abstention_questions}")

    print("\nAnswer Metrics:")
    print(f"Behavior Accuracy: {summary.behavior_accuracy:.4f}")
    print(f"Mean Correctness: {summary.mean_correctness:.4f}")
    print(f"Mean Source Document Accuracy: {summary.mean_source_document_accuracy:.4f}")
    print(f"Abstention Accuracy: {summary.abstention_accuracy:.4f}")

    print(format_answer_question_results(summary.question_results))


if __name__ == "__main__":
    main()
