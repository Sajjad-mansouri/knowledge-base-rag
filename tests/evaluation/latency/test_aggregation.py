import pytest

from evaluation.latency.aggregation import aggregate_latency_results
from evaluation.latency.results import LatencyQuestionResult


def _result(
    question_id: str,
    *,
    status: str = "success",
    retrieval_ms: float | None = 10.0,
    context_building_ms: float | None = 20.0,
    generation_ms: float | None = 30.0,
    end_to_end_ms: float = 60.0,
) -> LatencyQuestionResult:
    return LatencyQuestionResult(
        question_id=question_id,
        status=status,
        retrieval_ms=retrieval_ms,
        context_building_ms=context_building_ms,
        generation_ms=generation_ms,
        end_to_end_ms=end_to_end_ms,
        actual_behavior="answer" if status == "success" else None,
    )


def test_aggregates_latency_statistics_with_linear_percentiles() -> None:
    results = tuple(
        _result(
            f"question_{value}",
            retrieval_ms=float(value),
            context_building_ms=float(value),
            generation_ms=float(value),
            end_to_end_ms=float(value),
        )
        for value in (10, 20, 30, 40)
    )

    statistics = aggregate_latency_results(results)

    for stage in statistics.values():
        assert stage.sample_count == 4
        assert stage.mean_ms == 25.0
        assert stage.median_ms == 25.0
        assert stage.p95_ms == pytest.approx(38.5)
        assert stage.p99_ms == pytest.approx(39.7)


def test_aggregates_single_measurement() -> None:
    statistics = aggregate_latency_results((_result("db_001"),))

    for stage in statistics.values():
        assert stage.sample_count == 1
        assert stage.mean_ms == 60.0 if stage is statistics["end_to_end"] else 10.0
        assert stage.p95_ms == stage.mean_ms
        assert stage.p99_ms == stage.mean_ms


def test_returns_empty_statistics_when_no_results_exist() -> None:
    statistics = aggregate_latency_results(())

    for stage in statistics.values():
        assert stage.sample_count == 0
        assert stage.mean_ms is None
        assert stage.median_ms is None
        assert stage.p95_ms is None
        assert stage.p99_ms is None


def test_ignores_unexecuted_stages() -> None:
    results = (
        _result(
            "db_001",
            context_building_ms=None,
            generation_ms=None,
        ),
    )

    statistics = aggregate_latency_results(results)

    assert statistics["retrieval"].sample_count == 1
    assert statistics["context_building"].sample_count == 0
    assert statistics["generation"].sample_count == 0
    assert statistics["end_to_end"].sample_count == 1


def test_excludes_failed_questions_from_statistics() -> None:
    results = (
        _result("db_001", retrieval_ms=10.0, end_to_end_ms=20.0),
        _result(
            "db_002",
            status="failed",
            retrieval_ms=1000.0,
            end_to_end_ms=2000.0,
        ),
    )

    statistics = aggregate_latency_results(results)

    assert statistics["retrieval"].sample_count == 1
    assert statistics["retrieval"].mean_ms == 10.0
    assert statistics["end_to_end"].sample_count == 1
    assert statistics["end_to_end"].mean_ms == 20.0
