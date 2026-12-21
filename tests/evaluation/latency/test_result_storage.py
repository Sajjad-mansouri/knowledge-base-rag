import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from evaluation.latency.result_storage import (
    LATENCY_RESULTS_VERSION,
    _serialize_summary,
    load_latency_results,
    save_latency_results,
)
from evaluation.latency.results import (
    LatencyEvaluationSummary,
    LatencyQuestionResult,
    LatencyStatistics,
)


def create_statistics(
    sample_count: int,
    value: float | None,
) -> LatencyStatistics:
    return LatencyStatistics(
        sample_count=sample_count,
        mean_ms=value,
        median_ms=value,
        p95_ms=value,
        p99_ms=value,
    )


def create_summary() -> LatencyEvaluationSummary:
    result = LatencyQuestionResult(
        question_id="db_001",
        status="success",
        retrieval_ms=10.0,
        context_building_ms=20.0,
        generation_ms=30.0,
        end_to_end_ms=60.0,
        actual_behavior="answer",
    )

    return LatencyEvaluationSummary(
        started_at=datetime(2026, 12, 20, 12, 0, tzinfo=UTC),
        completed_at=datetime(2026, 12, 20, 12, 1, tzinfo=UTC),
        total_questions=1,
        successful_questions=1,
        failed_questions=0,
        retrieval=create_statistics(1, 10.0),
        context_building=create_statistics(1, 20.0),
        generation=create_statistics(1, 30.0),
        end_to_end=create_statistics(1, 60.0),
        question_results=(result,),
    )


def test_serializes_summary() -> None:
    data = _serialize_summary(create_summary())

    assert data == {
        "version": LATENCY_RESULTS_VERSION,
        "started_at": "2026-12-20T12:00:00+00:00",
        "completed_at": "2026-12-20T12:01:00+00:00",
        "metrics": {
            "total_questions": 1,
            "successful_questions": 1,
            "failed_questions": 0,
            "retrieval": {
                "sample_count": 1,
                "mean_ms": 10.0,
                "median_ms": 10.0,
                "p95_ms": 10.0,
                "p99_ms": 10.0,
            },
            "context_building": {
                "sample_count": 1,
                "mean_ms": 20.0,
                "median_ms": 20.0,
                "p95_ms": 20.0,
                "p99_ms": 20.0,
            },
            "generation": {
                "sample_count": 1,
                "mean_ms": 30.0,
                "median_ms": 30.0,
                "p95_ms": 30.0,
                "p99_ms": 30.0,
            },
            "end_to_end": {
                "sample_count": 1,
                "mean_ms": 60.0,
                "median_ms": 60.0,
                "p95_ms": 60.0,
                "p99_ms": 60.0,
            },
        },
        "results": [
            {
                "question_id": "db_001",
                "status": "success",
                "retrieval_ms": 10.0,
                "context_building_ms": 20.0,
                "generation_ms": 30.0,
                "end_to_end_ms": 60.0,
                "actual_behavior": "answer",
            }
        ],
    }


def test_saves_summary_to_json_file(tmp_path) -> None:
    path = tmp_path / "results" / "latency.json"

    save_latency_results(path, create_summary())

    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["version"] == LATENCY_RESULTS_VERSION
    assert data["metrics"]["total_questions"] == 1
    assert data["results"][0]["question_id"] == "db_001"
    assert not path.with_suffix(".json.tmp").exists()


def test_replaces_existing_results_file(tmp_path) -> None:
    path = tmp_path / "latency.json"
    path.write_text('{"old": true}\n', encoding="utf-8")

    save_latency_results(path, create_summary())

    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["version"] == LATENCY_RESULTS_VERSION
    assert "old" not in data


def test_removes_temporary_file_when_write_fails(
    tmp_path,
    monkeypatch,
) -> None:
    path = tmp_path / "latency.json"
    original_content = '{"old": true}\n'
    path.write_text(original_content, encoding="utf-8")
    temporary_path = path.with_suffix(".json.tmp")

    def fail_write(*args, **kwargs) -> None:
        raise OSError("Write failed")

    monkeypatch.setattr(Path, "write_text", fail_write)

    with pytest.raises(OSError, match="Write failed"):
        save_latency_results(path, create_summary())

    assert path.read_text(encoding="utf-8") == original_content
    assert not temporary_path.exists()


def test_loads_saved_summary(tmp_path) -> None:
    path = tmp_path / "latency.json"
    summary = create_summary()

    save_latency_results(path, summary)

    assert load_latency_results(path) == summary


def test_raises_error_when_results_file_does_not_exist(tmp_path) -> None:
    with pytest.raises(ValueError, match="could not be read"):
        load_latency_results(tmp_path / "missing.json")


def test_raises_error_when_results_file_contains_invalid_json(tmp_path) -> None:
    path = tmp_path / "latency.json"
    path.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(ValueError, match="could not be read"):
        load_latency_results(path)


def test_rejects_unsupported_results_version(tmp_path) -> None:
    path = tmp_path / "latency.json"
    data = _serialize_summary(create_summary())
    data["version"] = LATENCY_RESULTS_VERSION + 1
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported latency results version"):
        load_latency_results(path)


@pytest.mark.parametrize(
    "field", ["version", "started_at", "completed_at", "metrics", "results"]
)
def test_rejects_missing_artifact_fields(tmp_path, field: str) -> None:
    path = tmp_path / "latency.json"
    data = _serialize_summary(create_summary())
    del data[field]
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="invalid artifact"):
        load_latency_results(path)


def test_rejects_unexpected_artifact_fields(tmp_path) -> None:
    path = tmp_path / "latency.json"
    data = _serialize_summary(create_summary())
    data["unexpected"] = None
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="invalid artifact"):
        load_latency_results(path)


@pytest.mark.parametrize("version", [1.0, True, "1"])
def test_rejects_non_integer_results_version(tmp_path, version) -> None:
    path = tmp_path / "latency.json"
    data = _serialize_summary(create_summary())
    data["version"] = version
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported latency results version"):
        load_latency_results(path)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("retrieval_ms", -0.1),
        ("context_building_ms", float("inf")),
        ("generation_ms", float("nan")),
        ("end_to_end_ms", True),
        ("end_to_end_ms", "invalid"),
    ],
)
def test_rejects_invalid_latency_measurements(
    tmp_path,
    field: str,
    value: object,
) -> None:
    path = tmp_path / "latency.json"
    data = _serialize_summary(create_summary())
    data["results"][0][field] = value
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="invalid .* latency"):
        load_latency_results(path)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("status", None),
        ("status", 1),
        ("status", "unknown"),
        ("actual_behavior", 1),
        ("actual_behavior", "unknown"),
    ],
)
def test_rejects_invalid_status_and_behavior(
    tmp_path,
    field: str,
    value: object,
) -> None:
    path = tmp_path / "latency.json"
    data = _serialize_summary(create_summary())
    data["results"][0][field] = value
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError):
        load_latency_results(path)


def test_rejects_missing_behavior_for_successful_result(tmp_path) -> None:
    path = tmp_path / "latency.json"
    data = _serialize_summary(create_summary())
    data["results"][0]["actual_behavior"] = None
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="missing actual behavior"):
        load_latency_results(path)


def test_rejects_behavior_for_failed_result(tmp_path) -> None:
    path = tmp_path / "latency.json"
    data = _serialize_summary(create_summary())
    data["results"][0]["status"] = "failed"
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="unexpected behavior"):
        load_latency_results(path)


def test_rejects_inconsistent_question_counts(tmp_path) -> None:
    path = tmp_path / "latency.json"
    data = _serialize_summary(create_summary())
    data["metrics"]["successful_questions"] = 0
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="counts are inconsistent"):
        load_latency_results(path)


def test_rejects_mismatched_result_count(tmp_path) -> None:
    path = tmp_path / "latency.json"
    data = _serialize_summary(create_summary())
    data["results"].clear()
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="result count does not match"):
        load_latency_results(path)


def test_rejects_duplicate_question_ids(tmp_path) -> None:
    path = tmp_path / "latency.json"
    data = _serialize_summary(create_summary())
    data["metrics"]["total_questions"] = 2
    data["metrics"]["successful_questions"] = 2
    data["results"].append(data["results"][0].copy())
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate question IDs"):
        load_latency_results(path)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("mean_ms", -1),
        ("median_ms", float("inf")),
        ("p95_ms", float("nan")),
        ("p99_ms", True),
    ],
)
def test_rejects_invalid_stage_statistics(tmp_path, field: str, value: object) -> None:
    path = tmp_path / "latency.json"
    data = _serialize_summary(create_summary())
    data["metrics"]["retrieval"][field] = value
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError):
        load_latency_results(path)


def test_rejects_inconsistent_stage_statistics(tmp_path) -> None:
    path = tmp_path / "latency.json"
    data = _serialize_summary(create_summary())
    data["metrics"]["retrieval"]["mean_ms"] = 99.0
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="statistics do not match"):
        load_latency_results(path)


def test_rejects_naive_timestamp(tmp_path) -> None:
    path = tmp_path / "latency.json"
    data = _serialize_summary(create_summary())
    data["started_at"] = "2026-12-20T12:00:00"
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="timezone-aware"):
        load_latency_results(path)


def test_rejects_completed_at_before_started_at(tmp_path) -> None:
    path = tmp_path / "latency.json"
    data = _serialize_summary(create_summary())
    data["completed_at"] = "2026-12-20T11:00:00+00:00"
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="timestamps are inconsistent"):
        load_latency_results(path)
