from tests.evaluation.answer_reporting import format_answer_question_results
from tests.evaluation.answer_results import (
    AnswerQuestionEvaluationResult,
    RequiredFactResult,
)


def test_formats_answerable_question_results() -> None:
    result = AnswerQuestionEvaluationResult(
        question_id="db_001",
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

    report = format_answer_question_results((result,))

    assert "db_001: expected=answer, actual=answer" in report
    assert "Correctness: 0.5000" in report
    assert "Source Document Accuracy: 1.0000" in report
    assert "Required Fact [matched]: atomicity" in report
    assert "Required Fact [missing]: consistency" in report
    assert "Abstention Correct" not in report


def test_formats_abstention_question_results() -> None:
    result = AnswerQuestionEvaluationResult(
        question_id="db_006",
        expected_behavior="abstain",
        actual_behavior="abstain",
        required_fact_results=(),
        correctness_score=None,
        source_document_accuracy=None,
        abstention_correct=True,
    )

    report = format_answer_question_results((result,))

    assert "db_006: expected=abstain, actual=abstain" in report
    assert "Abstention Correct: True" in report
    assert "  Correctness:" not in report
    assert "  Source Document Accuracy:" not in report


def test_formats_incorrect_abstention_question_results() -> None:
    result = AnswerQuestionEvaluationResult(
        question_id="pg_010",
        expected_behavior="abstain",
        actual_behavior="answer",
        required_fact_results=(),
        correctness_score=None,
        source_document_accuracy=None,
        abstention_correct=False,
    )

    report = format_answer_question_results((result,))

    assert "pg_010: expected=abstain, actual=answer" in report
    assert "Abstention Correct: False" in report


def test_formats_empty_results() -> None:
    report = format_answer_question_results(())

    assert "Evaluation Method:" in report
    assert report.endswith("Question Results:")
