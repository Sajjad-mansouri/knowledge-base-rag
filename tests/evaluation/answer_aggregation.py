from datetime import datetime

from tests.evaluation.answer_results import (
    AnswerEvaluationSummary,
    AnswerQuestionEvaluationResult,
)


def aggregate_answer_results(
    results: tuple[AnswerQuestionEvaluationResult, ...],
    evaluated_at: datetime,
) -> AnswerEvaluationSummary:
    """Aggregate per-question answer evaluation metrics."""

    answerable_questions = sum(
        result.expected_behavior == "answer" for result in results
    )
    abstention_questions = sum(
        result.expected_behavior == "abstain" for result in results
    )

    def mean_metric(
        attribute: str,
        expected_behavior: str | None = None,
    ) -> float:
        values = [
            value
            for result in results
            if (
                expected_behavior is None
                or result.expected_behavior == expected_behavior
            )
            and (value := getattr(result, attribute)) is not None
        ]

        if not values:
            return 0.0

        return sum(values) / len(values)

    behavior_accuracy = (
        sum(result.expected_behavior == result.actual_behavior for result in results)
        / len(results)
        if results
        else 0.0
    )
    return AnswerEvaluationSummary(
        evaluated_at=evaluated_at,
        total_questions=len(results),
        answerable_questions=answerable_questions,
        abstention_questions=abstention_questions,
        mean_correctness=mean_metric("correctness_score"),
        mean_source_document_accuracy=mean_metric("source_document_accuracy"),
        behavior_accuracy=behavior_accuracy,
        abstention_accuracy=mean_metric(
            "abstention_correct",
            expected_behavior="abstain",
        ),
        question_results=results,
    )
