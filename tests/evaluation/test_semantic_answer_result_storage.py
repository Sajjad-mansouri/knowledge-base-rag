import json
from datetime import UTC, datetime

import pytest

from tests.evaluation.semantic_answer_checkpoint import (
    SemanticAnswerCheckpoint,
)
from tests.evaluation.semantic_answer_result_storage import (
    SEMANTIC_ANSWER_RESULTS_VERSION,
    _serialize_summary,
    load_semantic_answer_checkpoint,
    load_semantic_answer_results,
    save_semantic_answer_checkpoint,
    save_semantic_answer_results,
)
from tests.evaluation.semantic_answer_results import (
    SemanticAnswerEvaluationSummary,
    SemanticFactResult,
    SemanticQuestionResult,
)


def create_summary() -> SemanticAnswerEvaluationSummary:
    return SemanticAnswerEvaluationSummary(
        evaluated_at=datetime(2026, 12, 21, 10, 0, tzinfo=UTC),
        total_questions=2,
        answerable_questions=1,
        abstention_questions=1,
        mean_semantic_score=0.5,
        supported_facts=1,
        not_supported_facts=1,
        uncertain_facts=0,
        question_results=(
            SemanticQuestionResult(
                question_id="db_001",
                fact_results=(
                    SemanticFactResult(
                        fact="ACID guarantees atomicity.",
                        verdict="supported",
                        reason="The answer explains atomic transactions.",
                    ),
                    SemanticFactResult(
                        fact="ACID guarantees isolation.",
                        verdict="not_supported",
                        reason="The answer does not explain isolation.",
                    ),
                ),
                semantic_score=0.5,
                supported_count=1,
                not_supported_count=1,
                uncertain_count=0,
            ),
            SemanticQuestionResult(
                question_id="db_006",
                fact_results=(),
                semantic_score=None,
                supported_count=0,
                not_supported_count=0,
                uncertain_count=0,
            ),
        ),
    )


def test_serialize_summary() -> None:
    summary = create_summary()

    data = _serialize_summary(summary)

    assert data == {
        "version": SEMANTIC_ANSWER_RESULTS_VERSION,
        "evaluated_at": "2026-12-21T10:00:00+00:00",
        "metrics": {
            "total_questions": 2,
            "answerable_questions": 1,
            "abstention_questions": 1,
            "mean_semantic_score": 0.5,
            "supported_facts": 1,
            "not_supported_facts": 1,
            "uncertain_facts": 0,
        },
        "results": [
            {
                "question_id": "db_001",
                "fact_results": [
                    {
                        "fact": "ACID guarantees atomicity.",
                        "verdict": "supported",
                        "reason": "The answer explains atomic transactions.",
                    },
                    {
                        "fact": "ACID guarantees isolation.",
                        "verdict": "not_supported",
                        "reason": "The answer does not explain isolation.",
                    },
                ],
                "semantic_score": 0.5,
                "supported_count": 1,
                "not_supported_count": 1,
                "uncertain_count": 0,
            },
            {
                "question_id": "db_006",
                "fact_results": [],
                "semantic_score": None,
                "supported_count": 0,
                "not_supported_count": 0,
                "uncertain_count": 0,
            },
        ],
    }


def test_save_semantic_answer_results_atomically(tmp_path) -> None:
    path = tmp_path / "nested" / "semantic_answers.json"

    save_semantic_answer_results(path, create_summary())

    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["version"] == SEMANTIC_ANSWER_RESULTS_VERSION
    assert len(data["results"]) == 2
    assert not path.with_suffix(".json.tmp").exists()


def test_load_semantic_answer_results(tmp_path) -> None:
    path = tmp_path / "semantic_answers.json"
    summary = create_summary()
    save_semantic_answer_results(path, summary)

    loaded = load_semantic_answer_results(path)

    assert loaded == summary


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("version", 999),
        ("evaluated_at", "invalid"),
        ("evaluated_at", "2026-12-21T10:00:00"),
    ],
)
def test_load_rejects_invalid_artifact_metadata(
    tmp_path,
    field: str,
    value: object,
) -> None:
    path = tmp_path / "semantic_answers.json"
    save_semantic_answer_results(path, create_summary())

    data = json.loads(path.read_text(encoding="utf-8"))
    data[field] = value
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError):
        load_semantic_answer_results(path)


@pytest.mark.parametrize(
    ("metric", "value"),
    [
        ("supported_facts", 2),
        ("not_supported_facts", 0),
        ("uncertain_facts", 1),
        ("mean_semantic_score", 0.75),
        ("answerable_questions", 2),
        ("abstention_questions", 0),
    ],
)
def test_load_rejects_inconsistent_aggregate_metrics(
    tmp_path,
    metric: str,
    value: int | float,
) -> None:
    path = tmp_path / "semantic_answers.json"
    save_semantic_answer_results(path, create_summary())

    data = json.loads(path.read_text(encoding="utf-8"))
    data["metrics"][metric] = value
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError):
        load_semantic_answer_results(path)


@pytest.mark.parametrize(
    "content",
    [
        "",
        "null",
        "[]",
        '{"version": 1}',
    ],
)
def test_load_rejects_invalid_json_artifacts(tmp_path, content: str) -> None:
    path = tmp_path / "semantic_answers.json"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError):
        load_semantic_answer_results(path)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("fact", ""),
        ("verdict", "invalid"),
        ("reason", ""),
    ],
)
def test_load_rejects_invalid_fact_results(
    tmp_path,
    field: str,
    value: str,
) -> None:
    path = tmp_path / "semantic_answers.json"
    save_semantic_answer_results(path, create_summary())

    data = json.loads(path.read_text(encoding="utf-8"))
    data["results"][0]["fact_results"][0][field] = value
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError):
        load_semantic_answer_results(path)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("supported_count", 2),
        ("not_supported_count", 0),
        ("uncertain_count", 1),
        ("semantic_score", 1.0),
    ],
)
def test_load_rejects_inconsistent_question_results(
    tmp_path,
    field: str,
    value: int | float,
) -> None:
    path = tmp_path / "semantic_answers.json"
    save_semantic_answer_results(path, create_summary())

    data = json.loads(path.read_text(encoding="utf-8"))
    data["results"][0][field] = value
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError):
        load_semantic_answer_results(path)


def test_load_rejects_duplicate_question_ids(tmp_path) -> None:
    path = tmp_path / "semantic_answers.json"
    save_semantic_answer_results(path, create_summary())

    data = json.loads(path.read_text(encoding="utf-8"))
    data["results"][1]["question_id"] = "db_001"
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError):
        load_semantic_answer_results(path)


def test_save_and_load_semantic_answer_checkpoint(tmp_path) -> None:
    path = tmp_path / "semantic_checkpoint.json"
    summary = create_summary()
    checkpoint = SemanticAnswerCheckpoint(
        completed_results=summary.question_results[:1],
    )

    save_semantic_answer_checkpoint(path, checkpoint)
    loaded = load_semantic_answer_checkpoint(path)

    assert loaded == checkpoint


def test_save_semantic_answer_checkpoint_atomically(tmp_path) -> None:
    path = tmp_path / "nested" / "semantic_checkpoint.json"
    checkpoint = SemanticAnswerCheckpoint(
        completed_results=create_summary().question_results[:1],
    )

    save_semantic_answer_checkpoint(path, checkpoint)

    assert path.exists()
    assert not path.with_suffix(".json.tmp").exists()


def test_load_rejects_duplicate_checkpoint_question_ids(tmp_path) -> None:
    path = tmp_path / "semantic_checkpoint.json"
    result = create_summary().question_results[0]
    checkpoint = SemanticAnswerCheckpoint(
        completed_results=(result, result),
    )

    with pytest.raises(ValueError, match="duplicate question IDs"):
        save_semantic_answer_checkpoint(path, checkpoint)
