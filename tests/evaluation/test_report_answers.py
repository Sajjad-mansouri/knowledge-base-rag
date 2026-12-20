from datetime import UTC, datetime
from pathlib import Path

from tests.evaluation.answer_results import (
    AnswerEvaluationSummary,
    AnswerQuestionEvaluationResult,
    RequiredFactResult,
)
from tests.evaluation.report_answers import main


def create_summary() -> AnswerEvaluationSummary:
    result = AnswerQuestionEvaluationResult(
        question_id="db_001",
        answer="Transactions guarantee atomicity.",
        expected_behavior="answer",
        actual_behavior="answer",
        required_fact_results=(RequiredFactResult(fact="atomicity", matched=True),),
        correctness_score=1.0,
        source_document_accuracy=1.0,
        abstention_correct=None,
    )

    return AnswerEvaluationSummary(
        evaluated_at=datetime(2026, 12, 20, 12, 0, tzinfo=UTC),
        total_questions=1,
        answerable_questions=1,
        abstention_questions=0,
        mean_correctness=1.0,
        mean_source_document_accuracy=1.0,
        behavior_accuracy=1.0,
        abstention_accuracy=0.0,
        question_results=(result,),
    )


def test_reports_persisted_answer_results(tmp_path, monkeypatch, capsys) -> None:
    results_directory = tmp_path / "results"
    expected_path = results_directory / "answers.json"
    summary = create_summary()
    loaded_paths: list[Path] = []

    def fake_load_answer_results(path: Path) -> AnswerEvaluationSummary:
        loaded_paths.append(path)
        return summary

    monkeypatch.setattr(
        "tests.evaluation.report_answers.RESULTS_DIRECTORY",
        results_directory,
    )
    monkeypatch.setattr(
        "tests.evaluation.report_answers.load_answer_results",
        fake_load_answer_results,
    )

    main()

    output = capsys.readouterr().out

    assert loaded_paths == [expected_path]
    assert f"Results loaded from: {expected_path}" in output
    assert "Evaluated at: 2026-12-20T12:00:00+00:00" in output
    assert "Total questions: 1" in output
    assert "Answerable questions: 1" in output
    assert "Abstention questions: 0" in output
    assert "Mean Correctness: 1.0000" in output
    assert "Mean Source Document Accuracy: 1.0000" in output
    assert "Abstention Accuracy: 0.0000" in output
    assert "db_001: expected=answer, actual=answer" in output
    assert "Required Fact [matched]: atomicity" in output
