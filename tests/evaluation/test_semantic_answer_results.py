from dataclasses import FrozenInstanceError
from datetime import UTC, datetime

import pytest

from tests.evaluation.semantic_answer_results import (
    SEMANTIC_FACT_VERDICTS,
    SemanticAnswerEvaluationSummary,
    SemanticFactResult,
    SemanticQuestionResult,
)


def test_semantic_fact_result_stores_evaluation_details() -> None:
    result = SemanticFactResult(
        fact="B-Tree indexes support range queries.",
        verdict="supported",
        reason="The answer explains range-query support.",
    )

    assert result.fact == "B-Tree indexes support range queries."
    assert result.verdict == "supported"
    assert result.reason == "The answer explains range-query support."


def test_semantic_fact_result_is_immutable() -> None:
    result = SemanticFactResult(
        fact="A",
        verdict="supported",
        reason="Supported by the answer.",
    )

    with pytest.raises(FrozenInstanceError):
        result.verdict = "uncertain"  # type: ignore[misc]


def test_semantic_fact_verdicts_define_expected_values() -> None:
    assert SEMANTIC_FACT_VERDICTS == {
        "supported",
        "not_supported",
        "uncertain",
    }


def test_semantic_question_result_stores_aggregated_fact_results() -> None:
    fact_results = (
        SemanticFactResult("Fact A", "supported", "Supported."),
        SemanticFactResult("Fact B", "not_supported", "Missing."),
        SemanticFactResult("Fact C", "uncertain", "Ambiguous."),
    )

    result = SemanticQuestionResult(
        question_id="db_001",
        fact_results=fact_results,
        semantic_score=1 / 3,
        supported_count=1,
        not_supported_count=1,
        uncertain_count=1,
    )

    assert result.question_id == "db_001"
    assert result.fact_results == fact_results
    assert result.semantic_score == pytest.approx(1 / 3)
    assert result.supported_count == 1
    assert result.not_supported_count == 1
    assert result.uncertain_count == 1


def test_semantic_question_result_allows_missing_score() -> None:
    result = SemanticQuestionResult(
        question_id="db_001",
        fact_results=(),
        semantic_score=None,
        supported_count=0,
        not_supported_count=0,
        uncertain_count=0,
    )

    assert result.semantic_score is None


def test_semantic_summary_stores_aggregated_results() -> None:
    evaluated_at = datetime.now(UTC)
    question_result = SemanticQuestionResult(
        question_id="db_001",
        fact_results=(SemanticFactResult("Fact A", "supported", "Supported."),),
        semantic_score=1.0,
        supported_count=1,
        not_supported_count=0,
        uncertain_count=0,
    )

    summary = SemanticAnswerEvaluationSummary(
        evaluated_at=evaluated_at,
        total_questions=1,
        answerable_questions=1,
        abstention_questions=0,
        mean_semantic_score=1.0,
        supported_facts=1,
        not_supported_facts=0,
        uncertain_facts=0,
        question_results=(question_result,),
    )

    assert summary.evaluated_at == evaluated_at
    assert summary.total_questions == 1
    assert summary.answerable_questions == 1
    assert summary.abstention_questions == 0
    assert summary.mean_semantic_score == 1.0
    assert summary.supported_facts == 1
    assert summary.question_results == (question_result,)
