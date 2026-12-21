import pytest

from evaluation.retrieval.aggregation import aggregate_results
from evaluation.retrieval.results import QuestionEvaluationResult


def create_result(
    question_id: str,
    question_type: str = "direct",
    recall: float | None = 1.0,
    precision: float | None = 0.8,
    reciprocal: float | None = 1.0,
    hit_rate: float | None = 1.0,
    section_coverage: float | None = 1.0,
) -> QuestionEvaluationResult:
    return QuestionEvaluationResult(
        question_id=question_id,
        question_type=question_type,
        retrieved_chunk_ids=("chunk-1", "chunk-2"),
        relevant_chunk_ids=frozenset({"chunk-1"}),
        expected_sections=frozenset({"ACID Properties"}),
        retrieved_sections=(("ACID Properties",), ("Isolation Levels",)),
        recall_at_k=recall,
        precision_at_k=precision,
        reciprocal_rank=reciprocal,
        hit_rate_at_k=hit_rate,
        section_coverage_at_k=section_coverage,
    )


def test_aggregates_question_counts() -> None:
    results = (
        create_result("q1", "direct"),
        create_result("q2", "multi_hop"),
        create_result(
            "q3",
            "unanswerable",
            None,
            None,
            None,
            None,
            None,
        ),
    )

    summary = aggregate_results(results)

    assert summary.total_questions == 3
    assert summary.evaluated_questions == 2
    assert summary.direct_questions == 1
    assert summary.multi_hop_questions == 1
    assert summary.unanswerable_questions == 1


def test_calculates_mean_metrics() -> None:
    results = (
        create_result(
            "q1",
            recall=1.0,
            precision=0.8,
            reciprocal=1.0,
            hit_rate=1.0,
            section_coverage=1.0,
        ),
        create_result(
            "q2",
            recall=0.5,
            precision=0.6,
            reciprocal=0.5,
            hit_rate=0.0,
            section_coverage=0.5,
        ),
    )

    summary = aggregate_results(results)

    assert summary.mean_recall_at_k == pytest.approx(0.75)
    assert summary.mean_precision_at_k == pytest.approx(0.7)
    assert summary.mean_reciprocal_rank == pytest.approx(0.75)
    assert summary.mean_hit_rate_at_k == pytest.approx(0.5)
    assert summary.mean_section_coverage_at_k == pytest.approx(0.75)


def test_excludes_unanswerable_questions_from_metric_averages() -> None:
    results = (
        create_result("q1", recall=1.0),
        create_result(
            "q2",
            "unanswerable",
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ),
    )

    summary = aggregate_results(results)

    assert summary.mean_recall_at_k == 1.0
    assert summary.mean_precision_at_k == 0.8
    assert summary.mean_reciprocal_rank == 1.0
    assert summary.mean_hit_rate_at_k == 1.0
    assert summary.mean_section_coverage_at_k == 1.0


def test_ignores_none_metric_values() -> None:
    results = (
        create_result("q1", recall=1.0),
        create_result("q2", recall=None),
    )

    summary = aggregate_results(results)

    assert summary.mean_recall_at_k == 1.0


def test_returns_zero_means_for_empty_results() -> None:
    summary = aggregate_results(())

    assert summary.total_questions == 0
    assert summary.evaluated_questions == 0
    assert summary.mean_recall_at_k == 0.0
    assert summary.mean_precision_at_k == 0.0
    assert summary.mean_reciprocal_rank == 0.0
    assert summary.mean_hit_rate_at_k == 0.0
    assert summary.mean_section_coverage_at_k == 0.0
    assert summary.question_results == ()
