"""Persist answer evaluation results."""

import json
from pathlib import Path

from tests.evaluation.answer_results import AnswerEvaluationSummary

ANSWER_RESULTS_VERSION = 1


def _serialize_summary(summary: AnswerEvaluationSummary) -> dict[str, object]:
    """Convert answer evaluation results to a JSON-compatible dictionary."""

    return {
        "version": ANSWER_RESULTS_VERSION,
        "metrics": {
            "total_questions": summary.total_questions,
            "answerable_questions": summary.answerable_questions,
            "abstention_questions": summary.abstention_questions,
            "mean_correctness": summary.mean_correctness,
            "mean_source_document_accuracy": summary.mean_source_document_accuracy,
            "abstention_accuracy": summary.abstention_accuracy,
        },
        "results": [
            {
                "question_id": result.question_id,
                "answer": result.answer,
                "expected_behavior": result.expected_behavior,
                "actual_behavior": result.actual_behavior,
                "correctness_score": result.correctness_score,
                "source_document_accuracy": result.source_document_accuracy,
                "abstention_correct": result.abstention_correct,
                "required_fact_results": [
                    {
                        "fact": fact_result.fact,
                        "matched": fact_result.matched,
                    }
                    for fact_result in result.required_fact_results
                ],
            }
            for result in summary.question_results
        ],
    }


def save_answer_results(
    path: Path,
    summary: AnswerEvaluationSummary,
) -> None:
    """Atomically save answer evaluation results."""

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
