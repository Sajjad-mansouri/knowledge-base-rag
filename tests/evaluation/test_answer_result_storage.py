import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from tests.evaluation.answer_result_storage import (
    ANSWER_RESULTS_VERSION,
    _serialize_summary,
    load_answer_results,
    save_answer_results,
)
from tests.evaluation.answer_results import (
    AnswerEvaluationSummary,
    AnswerQuestionEvaluationResult,
    RequiredFactResult,
)


def create_summary() -> AnswerEvaluationSummary:
    result = AnswerQuestionEvaluationResult(
        question_id="db_001",
        answer="Transactions guarantee atomicity.",
        expected_behavior="answer",
        actual_behavior="answer",
        required_fact_results=(
            RequiredFactResult(fact="atomicity", matched=True),
            RequiredFactResult(fact="consistency", matched=False),
        ),
        correctness_score=0.5,
        source_document_accuracy=1.0,
        abstention_correct=None,
    )

    return AnswerEvaluationSummary(
        evaluated_at=datetime(2026, 12, 20, 12, 0, tzinfo=UTC),
        total_questions=1,
        answerable_questions=1,
        abstention_questions=0,
        mean_correctness=0.5,
        mean_source_document_accuracy=1.0,
        abstention_accuracy=0.0,
        behavior_accuracy=1.0,
        question_results=(result,),
    )


def test_serializes_summary() -> None:
    data = _serialize_summary(create_summary())

    assert data == {
        "version": ANSWER_RESULTS_VERSION,
        "evaluated_at": "2026-12-20T12:00:00+00:00",
        "metrics": {
            "total_questions": 1,
            "answerable_questions": 1,
            "abstention_questions": 0,
            "mean_correctness": 0.5,
            "mean_source_document_accuracy": 1.0,
            "abstention_accuracy": 0.0,
            "behavior_accuracy": 1.0,
        },
        "results": [
            {
                "question_id": "db_001",
                "answer": "Transactions guarantee atomicity.",
                "expected_behavior": "answer",
                "actual_behavior": "answer",
                "correctness_score": 0.5,
                "source_document_accuracy": 1.0,
                "abstention_correct": None,
                "required_fact_results": [
                    {"fact": "atomicity", "matched": True},
                    {"fact": "consistency", "matched": False},
                ],
            }
        ],
    }


def test_saves_summary_to_json_file(tmp_path) -> None:
    path = tmp_path / "results" / "answers.json"

    save_answer_results(path, create_summary())

    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["version"] == ANSWER_RESULTS_VERSION
    assert data["metrics"]["total_questions"] == 1
    assert data["results"][0]["question_id"] == "db_001"
    assert data["results"][0]["answer"] == "Transactions guarantee atomicity."
    assert not path.with_suffix(".json.tmp").exists()


def test_replaces_existing_results_file(tmp_path) -> None:
    path = tmp_path / "answers.json"
    path.write_text('{"old": true}\n', encoding="utf-8")

    save_answer_results(path, create_summary())

    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["version"] == ANSWER_RESULTS_VERSION
    assert "old" not in data


def test_removes_temporary_file_when_write_fails(
    tmp_path,
    monkeypatch,
) -> None:
    path = tmp_path / "answers.json"
    original_content = '{"old": true}\n'
    path.write_text(original_content, encoding="utf-8")
    temporary_path = path.with_suffix(".json.tmp")

    def fail_write(*args, **kwargs) -> None:
        raise OSError("Write failed")

    monkeypatch.setattr(Path, "write_text", fail_write)

    with pytest.raises(OSError, match="Write failed"):
        save_answer_results(path, create_summary())

    assert path.read_text(encoding="utf-8") == original_content
    assert not temporary_path.exists()


def test_loads_saved_summary(tmp_path) -> None:
    path = tmp_path / "answers.json"
    summary = create_summary()

    save_answer_results(path, summary)

    loaded_summary = load_answer_results(path)

    assert loaded_summary == summary


def test_raises_error_when_results_file_does_not_exist(tmp_path) -> None:
    with pytest.raises(ValueError, match="could not be read"):
        load_answer_results(tmp_path / "missing.json")


def test_raises_error_when_results_file_contains_invalid_json(tmp_path) -> None:
    path = tmp_path / "answers.json"
    path.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(ValueError, match="could not be read"):
        load_answer_results(path)


def test_rejects_unsupported_results_version(tmp_path) -> None:
    path = tmp_path / "answers.json"
    data = _serialize_summary(create_summary())
    data["version"] = ANSWER_RESULTS_VERSION + 1
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported answer results version"):
        load_answer_results(path)


@pytest.mark.parametrize(
    "field",
    ["version", "metrics", "results"],
)
def test_rejects_missing_artifact_fields(tmp_path, field: str) -> None:
    path = tmp_path / "answers.json"
    data = _serialize_summary(create_summary())
    del data[field]
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="invalid artifact"):
        load_answer_results(path)


@pytest.mark.parametrize(
    "field",
    ["unexpected"],
)
def test_rejects_unexpected_artifact_fields(tmp_path, field: str) -> None:
    path = tmp_path / "answers.json"
    data = _serialize_summary(create_summary())
    data[field] = None
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="invalid artifact"):
        load_answer_results(path)


def test_rejects_inconsistent_question_counts(tmp_path) -> None:
    path = tmp_path / "answers.json"
    data = _serialize_summary(create_summary())
    data["metrics"]["answerable_questions"] = 0
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="counts are inconsistent"):
        load_answer_results(path)


@pytest.mark.parametrize(
    "score",
    [-0.1, 1.1, float("inf"), float("nan"), True],
)
def test_rejects_invalid_mean_correctness(tmp_path, score: float) -> None:
    path = tmp_path / "answers.json"
    data = _serialize_summary(create_summary())
    data["metrics"]["mean_correctness"] = score
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="invalid mean correctness"):
        load_answer_results(path)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("expected_behavior", "unknown"),
        ("actual_behavior", "unknown"),
    ],
)
def test_rejects_invalid_behavior(tmp_path, field: str, value: str) -> None:
    path = tmp_path / "answers.json"
    data = _serialize_summary(create_summary())
    data["results"][0][field] = value
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="invalid .* behavior"):
        load_answer_results(path)


def test_rejects_mismatched_result_count(tmp_path) -> None:
    path = tmp_path / "answers.json"
    data = _serialize_summary(create_summary())
    data["results"].clear()
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="result count does not match"):
        load_answer_results(path)


def test_rejects_duplicate_question_ids(tmp_path) -> None:
    path = tmp_path / "answers.json"
    data = _serialize_summary(create_summary())
    data["metrics"]["total_questions"] = 2
    data["metrics"]["answerable_questions"] = 2
    data["results"].append(data["results"][0].copy())
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate question IDs"):
        load_answer_results(path)


def test_rejects_mismatched_behavior_counts(tmp_path) -> None:
    path = tmp_path / "answers.json"
    data = _serialize_summary(create_summary())
    data["metrics"]["answerable_questions"] = 0
    data["metrics"]["abstention_questions"] = 1
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="behavior counts do not match"):
        load_answer_results(path)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("fact", ""),
        ("matched", 1),
    ],
)
def test_rejects_invalid_required_fact_result(
    tmp_path,
    field: str,
    value: object,
) -> None:
    path = tmp_path / "answers.json"
    data = _serialize_summary(create_summary())
    data["results"][0]["required_fact_results"][0][field] = value
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError):
        load_answer_results(path)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("correctness_score", "invalid"),
        ("source_document_accuracy", True),
        ("abstention_correct", "true"),
    ],
)
def test_rejects_invalid_question_result_scores(
    tmp_path,
    field: str,
    value: object,
) -> None:
    path = tmp_path / "answers.json"
    data = _serialize_summary(create_summary())
    data["results"][0][field] = value
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError):
        load_answer_results(path)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("question_id", ""),
        ("answer", None),
    ],
)
def test_rejects_invalid_question_result_text(
    tmp_path,
    field: str,
    value: object,
) -> None:
    path = tmp_path / "answers.json"
    data = _serialize_summary(create_summary())
    data["results"][0][field] = value
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError):
        load_answer_results(path)


@pytest.mark.parametrize("value", [None, {}, "invalid", 1])
def test_rejects_non_list_results(tmp_path, value: object) -> None:
    path = tmp_path / "answers.json"
    data = _serialize_summary(create_summary())
    data["results"] = value
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="results list"):
        load_answer_results(path)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("mean_correctness", 0.8),
        ("mean_source_document_accuracy", 0.5),
        ("abstention_accuracy", 1.0),
    ],
)
def test_rejects_inconsistent_aggregate_metrics(
    tmp_path,
    field: str,
    value: float,
) -> None:
    path = tmp_path / "answers.json"
    data = _serialize_summary(create_summary())
    data["metrics"][field] = value
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="aggregate metrics do not match"):
        load_answer_results(path)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("correctness_score", None),
        ("source_document_accuracy", None),
        ("abstention_correct", False),
    ],
)
def test_rejects_inconsistent_answer_question_result(
    tmp_path,
    field: str,
    value: object,
) -> None:
    path = tmp_path / "answers.json"
    data = _serialize_summary(create_summary())
    data["results"][0][field] = value
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError):
        load_answer_results(path)


def test_rejects_scores_for_abstention_question(tmp_path) -> None:
    path = tmp_path / "answers.json"
    data = _serialize_summary(create_summary())

    result = data["results"][0]
    result["expected_behavior"] = "abstain"
    result["correctness_score"] = 0.5
    result["source_document_accuracy"] = 1.0

    data["metrics"]["answerable_questions"] = 0
    data["metrics"]["abstention_questions"] = 1
    data["metrics"]["mean_correctness"] = 0.0
    data["metrics"]["mean_source_document_accuracy"] = 0.0

    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="scores for an abstention case"):
        load_answer_results(path)


def test_rejects_required_facts_for_abstention_question(tmp_path) -> None:
    path = tmp_path / "answers.json"
    data = _serialize_summary(create_summary())

    result = data["results"][0]
    result["expected_behavior"] = "abstain"
    result["correctness_score"] = None
    result["source_document_accuracy"] = None
    result["abstention_correct"] = True

    data["metrics"]["answerable_questions"] = 0
    data["metrics"]["abstention_questions"] = 1
    data["metrics"]["mean_correctness"] = 0.0
    data["metrics"]["mean_source_document_accuracy"] = 0.0
    data["metrics"]["abstention_accuracy"] = 1.0

    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="required facts for an abstention case"):
        load_answer_results(path)


def test_rejects_missing_abstention_flag_for_abstention_question(tmp_path) -> None:
    path = tmp_path / "answers.json"
    data = _serialize_summary(create_summary())

    result = data["results"][0]
    result["expected_behavior"] = "abstain"
    result["correctness_score"] = None
    result["source_document_accuracy"] = None
    result["abstention_correct"] = None
    result["required_fact_results"] = []

    data["metrics"]["answerable_questions"] = 0
    data["metrics"]["abstention_questions"] = 1
    data["metrics"]["mean_correctness"] = 0.0
    data["metrics"]["mean_source_document_accuracy"] = 0.0

    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="missing the abstention flag"):
        load_answer_results(path)


def test_rejects_unexpected_abstention_flag_for_answer_question(tmp_path) -> None:
    path = tmp_path / "answers.json"
    data = _serialize_summary(create_summary())
    data["results"][0]["abstention_correct"] = True

    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="unexpected abstention flag"):
        load_answer_results(path)


@pytest.mark.parametrize("version", [1.0, True, "1"])
def test_rejects_non_integer_results_version(tmp_path, version) -> None:
    path = tmp_path / "answers.json"
    data = _serialize_summary(create_summary())
    data["version"] = version
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported answer results version"):
        load_answer_results(path)


@pytest.mark.parametrize(
    "evaluated_at",
    [
        None,
        123,
        {},
    ],
)
def test_rejects_non_string_evaluation_timestamp(
    tmp_path,
    evaluated_at: object,
) -> None:
    path = tmp_path / "answers.json"
    data = _serialize_summary(create_summary())
    data["evaluated_at"] = evaluated_at
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="invalid timestamp"):
        load_answer_results(path)


@pytest.mark.parametrize(
    "evaluated_at",
    [
        "invalid",
        "2026-13-40T12:00:00+00:00",
    ],
)
def test_rejects_invalid_evaluation_timestamp(
    tmp_path,
    evaluated_at: str,
) -> None:
    path = tmp_path / "answers.json"
    data = _serialize_summary(create_summary())
    data["evaluated_at"] = evaluated_at
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="invalid timestamp"):
        load_answer_results(path)


def test_rejects_naive_evaluation_timestamp(tmp_path) -> None:
    path = tmp_path / "answers.json"
    data = _serialize_summary(create_summary())
    data["evaluated_at"] = "2026-12-20T12:00:00"
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="timezone-aware"):
        load_answer_results(path)
