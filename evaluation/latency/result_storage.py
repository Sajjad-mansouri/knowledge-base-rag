"""Persist latency evaluation results."""

import json
import math
from datetime import datetime
from pathlib import Path

from evaluation.latency.aggregation import aggregate_latency_results
from evaluation.latency.results import (
    LATENCY_STAGES,
    LatencyEvaluationSummary,
    LatencyQuestionResult,
    LatencyStatistics,
)

LATENCY_RESULTS_VERSION = 1


def _serialize_summary(summary: LatencyEvaluationSummary) -> dict[str, object]:
    """Convert latency evaluation results to a JSON-compatible dictionary."""

    return {
        "version": LATENCY_RESULTS_VERSION,
        "started_at": summary.started_at.isoformat(),
        "completed_at": summary.completed_at.isoformat(),
        "metrics": {
            "total_questions": summary.total_questions,
            "successful_questions": summary.successful_questions,
            "failed_questions": summary.failed_questions,
            **{
                stage: _serialize_statistics(getattr(summary, stage))
                for stage in LATENCY_STAGES
            },
        },
        "results": [
            {
                "question_id": result.question_id,
                "status": result.status,
                "retrieval_ms": result.retrieval_ms,
                "context_building_ms": result.context_building_ms,
                "generation_ms": result.generation_ms,
                "end_to_end_ms": result.end_to_end_ms,
                "actual_behavior": result.actual_behavior,
            }
            for result in summary.question_results
        ],
    }


def _serialize_statistics(statistics: LatencyStatistics) -> dict[str, object]:
    """Convert stage statistics to a JSON-compatible dictionary."""

    return {
        "sample_count": statistics.sample_count,
        "mean_ms": statistics.mean_ms,
        "median_ms": statistics.median_ms,
        "p95_ms": statistics.p95_ms,
        "p99_ms": statistics.p99_ms,
    }


def save_latency_results(
    path: Path,
    summary: LatencyEvaluationSummary,
) -> None:
    """Atomically save latency evaluation results."""

    data = _serialize_summary(summary)

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(f"{path.suffix}.tmp")

    try:
        temporary_path.write_text(
            json.dumps(data, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _require_object(
    value: object,
    expected_fields: set[str],
    field: str,
) -> dict[str, object]:
    """Validate a JSON object with an exact set of fields."""

    if not isinstance(value, dict) or set(value) != expected_fields:
        raise ValueError(
            f"Persisted latency results contain an invalid {field} object."
        )

    return value


def _require_non_negative_number(
    value: object,
    field: str,
    *,
    nullable: bool = False,
) -> float | None:
    """Validate a finite non-negative latency measurement."""

    if nullable and value is None:
        return None

    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"Persisted latency results contain an invalid {field}.")

    return float(value)


def _parse_timestamp(value: object, field: str) -> datetime:
    """Parse and validate a timezone-aware timestamp."""

    if not isinstance(value, str):
        raise ValueError(f"Persisted latency results contain an invalid {field}.")

    try:
        timestamp = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(
            f"Persisted latency results contain an invalid {field}."
        ) from exc

    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError(f"Persisted latency results {field} must be timezone-aware.")

    return timestamp


def _parse_question_result(data: object) -> LatencyQuestionResult:
    """Parse and validate one latency question result."""

    fields = {
        "question_id",
        "status",
        "retrieval_ms",
        "context_building_ms",
        "generation_ms",
        "end_to_end_ms",
        "actual_behavior",
    }
    item = _require_object(data, fields, "question result")

    question_id = item["question_id"]
    status = item["status"]
    actual_behavior = item["actual_behavior"]

    if not isinstance(question_id, str) or not question_id.strip():
        raise ValueError("Persisted latency results contain an invalid question ID.")

    if not isinstance(status, str) or status not in ("success", "failed"):
        raise ValueError("Persisted latency results contain an invalid status.")

    if actual_behavior is not None and (
        not isinstance(actual_behavior, str)
        or actual_behavior not in ("answer", "abstain")
    ):
        raise ValueError(
            "Persisted latency results contain an invalid actual behavior."
        )

    if status == "success" and actual_behavior is None:
        raise ValueError(
            "Persisted successful latency results are missing actual behavior."
        )

    if status == "failed" and actual_behavior is not None:
        raise ValueError(
            "Persisted failed latency results contain an unexpected behavior."
        )

    return LatencyQuestionResult(
        question_id=question_id,
        status=status,
        retrieval_ms=_require_non_negative_number(
            item["retrieval_ms"],
            "retrieval latency",
            nullable=True,
        ),
        context_building_ms=_require_non_negative_number(
            item["context_building_ms"],
            "context building latency",
            nullable=True,
        ),
        generation_ms=_require_non_negative_number(
            item["generation_ms"],
            "generation latency",
            nullable=True,
        ),
        end_to_end_ms=_require_non_negative_number(
            item["end_to_end_ms"],
            "end-to-end latency",
        ),
        actual_behavior=actual_behavior,
    )


def _parse_statistics(data: object, stage: str) -> LatencyStatistics:
    """Parse and validate statistics for one pipeline stage."""

    fields = {
        "sample_count",
        "mean_ms",
        "median_ms",
        "p95_ms",
        "p99_ms",
    }
    item = _require_object(data, fields, f"{stage} statistics")

    sample_count = item["sample_count"]

    if (
        isinstance(sample_count, bool)
        or not isinstance(sample_count, int)
        or sample_count < 0
    ):
        raise ValueError(
            f"Persisted latency results contain an invalid {stage} sample count."
        )

    nullable = sample_count == 0

    return LatencyStatistics(
        sample_count=sample_count,
        mean_ms=_require_non_negative_number(
            item["mean_ms"],
            f"{stage} mean",
            nullable=nullable,
        ),
        median_ms=_require_non_negative_number(
            item["median_ms"],
            f"{stage} median",
            nullable=nullable,
        ),
        p95_ms=_require_non_negative_number(
            item["p95_ms"],
            f"{stage} p95",
            nullable=nullable,
        ),
        p99_ms=_require_non_negative_number(
            item["p99_ms"],
            f"{stage} p99",
            nullable=nullable,
        ),
    )


def _validate_statistics(
    persisted: LatencyStatistics,
    expected: LatencyStatistics,
    stage: str,
) -> None:
    """Validate persisted statistics against individual measurements."""

    if persisted.sample_count != expected.sample_count:
        raise ValueError(
            f"Persisted {stage} sample count does not match question results."
        )

    fields = ("mean_ms", "median_ms", "p95_ms", "p99_ms")

    for field in fields:
        actual_value = getattr(persisted, field)
        expected_value = getattr(expected, field)

        if actual_value is None or expected_value is None:
            if actual_value is not expected_value:
                raise ValueError(
                    f"Persisted {stage} statistics do not match question results."
                )
        elif not math.isclose(
            actual_value,
            expected_value,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise ValueError(
                f"Persisted {stage} statistics do not match question results."
            )


def load_latency_results(path: Path) -> LatencyEvaluationSummary:
    """Load and validate persisted latency evaluation results."""

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("Persisted latency results could not be read.") from exc

    artifact_fields = {
        "version",
        "started_at",
        "completed_at",
        "metrics",
        "results",
    }
    artifact = _require_object(data, artifact_fields, "artifact")

    version = artifact["version"]

    if (
        isinstance(version, bool)
        or not isinstance(version, int)
        or version != LATENCY_RESULTS_VERSION
    ):
        raise ValueError("Unsupported latency results version.")

    started_at = _parse_timestamp(artifact["started_at"], "start timestamp")
    completed_at = _parse_timestamp(artifact["completed_at"], "completion timestamp")

    if completed_at < started_at:
        raise ValueError("Persisted latency evaluation timestamps are inconsistent.")

    metrics_fields = {
        "total_questions",
        "successful_questions",
        "failed_questions",
        *LATENCY_STAGES,
    }
    metrics = _require_object(
        artifact["metrics"],
        metrics_fields,
        "metrics",
    )

    counts: dict[str, int] = {}

    for field in (
        "total_questions",
        "successful_questions",
        "failed_questions",
    ):
        value = metrics[field]

        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"Persisted latency results contain an invalid {field}.")

        counts[field] = value

    if counts["total_questions"] != (
        counts["successful_questions"] + counts["failed_questions"]
    ):
        raise ValueError("Persisted latency result counts are inconsistent.")

    raw_results = artifact["results"]

    if not isinstance(raw_results, list):
        raise ValueError("Persisted latency results must contain a results list.")

    results = tuple(_parse_question_result(item) for item in raw_results)

    if len(results) != counts["total_questions"]:
        raise ValueError("Persisted latency result count does not match metrics.")

    successful_count = sum(result.status == "success" for result in results)
    failed_count = sum(result.status == "failed" for result in results)

    if (
        successful_count != counts["successful_questions"]
        or failed_count != counts["failed_questions"]
    ):
        raise ValueError("Persisted latency result status counts do not match metrics.")

    question_ids = [result.question_id for result in results]

    if len(set(question_ids)) != len(question_ids):
        raise ValueError("Persisted latency results contain duplicate question IDs.")

    expected_statistics = aggregate_latency_results(results)
    parsed_statistics = {
        stage: _parse_statistics(metrics[stage], stage) for stage in LATENCY_STAGES
    }

    for stage in LATENCY_STAGES:
        _validate_statistics(
            parsed_statistics[stage],
            expected_statistics[stage],
            stage,
        )

    return LatencyEvaluationSummary(
        started_at=started_at,
        completed_at=completed_at,
        total_questions=counts["total_questions"],
        successful_questions=counts["successful_questions"],
        failed_questions=counts["failed_questions"],
        retrieval=parsed_statistics["retrieval"],
        context_building=parsed_statistics["context_building"],
        generation=parsed_statistics["generation"],
        end_to_end=parsed_statistics["end_to_end"],
        question_results=results,
    )
