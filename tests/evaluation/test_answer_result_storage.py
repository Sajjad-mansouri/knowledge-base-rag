import json
from pathlib import Path

import pytest

from tests.evaluation.answer_result_storage import (
    ANSWER_RESULTS_VERSION,
    _serialize_summary,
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
        total_questions=1,
        answerable_questions=1,
        abstention_questions=0,
        mean_correctness=0.5,
        mean_source_document_accuracy=1.0,
        abstention_accuracy=0.0,
        question_results=(result,),
    )


def test_serializes_summary() -> None:
    data = _serialize_summary(create_summary())

    assert data == {
        "version": ANSWER_RESULTS_VERSION,
        "metrics": {
            "total_questions": 1,
            "answerable_questions": 1,
            "abstention_questions": 0,
            "mean_correctness": 0.5,
            "mean_source_document_accuracy": 1.0,
            "abstention_accuracy": 0.0,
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
