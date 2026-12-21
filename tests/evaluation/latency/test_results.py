from datetime import UTC, datetime

from evaluation.latency.results import (
    LatencyEvaluationSummary,
    LatencyQuestionResult,
    LatencyStatistics,
)


def test_creates_successful_question_result() -> None:
    result = LatencyQuestionResult(
        question_id="db_001",
        status="success",
        retrieval_ms=120.5,
        context_building_ms=45.2,
        generation_ms=850.7,
        end_to_end_ms=1020.3,
        actual_behavior="answer",
    )

    assert result.question_id == "db_001"
    assert result.status == "success"
    assert result.retrieval_ms == 120.5
    assert result.context_building_ms == 45.2
    assert result.generation_ms == 850.7
    assert result.end_to_end_ms == 1020.3
    assert result.actual_behavior == "answer"


def test_creates_abstention_result_without_unexecuted_stages() -> None:
    result = LatencyQuestionResult(
        question_id="db_006",
        status="success",
        retrieval_ms=100.0,
        context_building_ms=None,
        generation_ms=None,
        end_to_end_ms=101.0,
        actual_behavior="abstain",
    )

    assert result.status == "success"
    assert result.context_building_ms is None
    assert result.generation_ms is None
    assert result.actual_behavior == "abstain"


def test_creates_failed_question_result() -> None:
    result = LatencyQuestionResult(
        question_id="db_001",
        status="failed",
        retrieval_ms=100.0,
        context_building_ms=None,
        generation_ms=None,
        end_to_end_ms=105.0,
        actual_behavior=None,
    )

    assert result.status == "failed"
    assert result.actual_behavior is None


def test_creates_latency_statistics() -> None:
    statistics = LatencyStatistics(
        sample_count=10,
        mean_ms=100.0,
        median_ms=95.0,
        p95_ms=150.0,
        p99_ms=180.0,
    )

    assert statistics.sample_count == 10
    assert statistics.mean_ms == 100.0
    assert statistics.median_ms == 95.0
    assert statistics.p95_ms == 150.0
    assert statistics.p99_ms == 180.0


def test_creates_latency_evaluation_summary() -> None:
    now = datetime.now(UTC)

    statistics = LatencyStatistics(
        sample_count=1,
        mean_ms=100.0,
        median_ms=100.0,
        p95_ms=100.0,
        p99_ms=100.0,
    )

    result = LatencyQuestionResult(
        question_id="db_001",
        status="success",
        retrieval_ms=20.0,
        context_building_ms=30.0,
        generation_ms=50.0,
        end_to_end_ms=100.0,
        actual_behavior="answer",
    )

    summary = LatencyEvaluationSummary(
        started_at=now,
        completed_at=now,
        total_questions=1,
        successful_questions=1,
        failed_questions=0,
        retrieval=statistics,
        context_building=statistics,
        generation=statistics,
        end_to_end=statistics,
        question_results=(result,),
    )

    assert summary.total_questions == 1
    assert summary.successful_questions == 1
    assert summary.failed_questions == 0
    assert summary.question_results == (result,)
