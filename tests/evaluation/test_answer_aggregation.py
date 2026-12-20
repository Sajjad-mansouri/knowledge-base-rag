from datetime import UTC, datetime

import pytest

from tests.evaluation.answer_aggregation import aggregate_answer_results
from tests.evaluation.answer_results import (
    AnswerQuestionEvaluationResult,
    RequiredFactResult,
)

EVALUATED_AT = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)


def create_result(
    question_id: str,
    expected_behavior: str = "answer",
    actual_behavior: str = "answer",
    correctness: float | None = 1.0,
    source_document_accuracy: float | None = 1.0,
    abstention_correct: bool | None = None,
) -> AnswerQuestionEvaluationResult:
    return AnswerQuestionEvaluationResult(
        question_id=question_id,
        answer="Generated answer",
        expected_behavior=expected_behavior,
        actual_behavior=actual_behavior,
        required_fact_results=(RequiredFactResult("Fact one", True),),
        correctness_score=correctness,
        source_document_accuracy=source_document_accuracy,
        abstention_correct=abstention_correct,
    )


def test_aggregates_question_counts() -> None:
    results = (
        create_result("q1"),
        create_result("q2", "abstain", "abstain", None, None, True),
        create_result("q3", "abstain", "answer", None, None, False),
    )

    summary = aggregate_answer_results(results, evaluated_at=EVALUATED_AT)

    assert summary.total_questions == 3
    assert summary.answerable_questions == 1
    assert summary.abstention_questions == 2


def test_calculates_mean_answer_metrics() -> None:
    results = (
        create_result("q1", correctness=1.0, source_document_accuracy=1.0),
        create_result("q2", correctness=0.5, source_document_accuracy=0.5),
    )

    summary = aggregate_answer_results(results, evaluated_at=EVALUATED_AT)

    assert summary.mean_correctness == pytest.approx(0.75)
    assert summary.mean_source_document_accuracy == pytest.approx(0.75)


def test_calculates_behavior_accuracy() -> None:
    results = (
        create_result("q1", "abstain", "abstain", None, None, True),
        create_result("q2", "abstain", "answer", None, None, False),
        create_result("q3", "abstain", "abstain", None, None, True),
        create_result("q4", "answer", "answer", 1.0, 1.0, True),
        create_result("q5", "answer", "abstain", 1.0, 1.0, False),
    )

    summary = aggregate_answer_results(results, evaluated_at=EVALUATED_AT)

    assert summary.behavior_accuracy == pytest.approx(3 / 5)
    assert summary.abstention_accuracy == pytest.approx(2 / 3)


def test_ignores_none_metric_values() -> None:
    results = (
        create_result("q1", correctness=1.0),
        create_result("q2", correctness=None),
    )

    summary = aggregate_answer_results(results, evaluated_at=EVALUATED_AT)

    assert summary.mean_correctness == 1.0


def test_returns_zero_means_for_empty_results() -> None:
    summary = aggregate_answer_results((), evaluated_at=EVALUATED_AT)

    assert summary.total_questions == 0
    assert summary.answerable_questions == 0
    assert summary.abstention_questions == 0
    assert summary.mean_correctness == 0.0
    assert summary.mean_source_document_accuracy == 0.0
    assert summary.abstention_accuracy == 0.0
    assert summary.behavior_accuracy == 0.0
    assert summary.question_results == ()


def test_returns_zero_abstention_accuracy_without_abstention_cases() -> None:
    results = (create_result("q1"),)

    summary = aggregate_answer_results(results, evaluated_at=EVALUATED_AT)

    assert summary.abstention_accuracy == 0.0


def test_returns_perfect_behavior_accuracy_without_abstention_cases() -> None:
    results = (create_result("q1"),)

    summary = aggregate_answer_results(results, evaluated_at=EVALUATED_AT)

    assert summary.behavior_accuracy == 1.0
    assert summary.abstention_accuracy == 0.0
