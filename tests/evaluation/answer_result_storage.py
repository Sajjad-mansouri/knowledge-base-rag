"""Persist answer evaluation results."""

import json
import math
from datetime import datetime
from pathlib import Path

from tests.evaluation.answer_dataset import EXPECTED_BEHAVIORS, ExpectedBehavior
from tests.evaluation.answer_results import (
    AnswerEvaluationSummary,
    AnswerQuestionEvaluationResult,
    RequiredFactResult,
)

ANSWER_RESULTS_VERSION = 3


def _serialize_summary(summary: AnswerEvaluationSummary) -> dict[str, object]:
    """Convert answer evaluation results to a JSON-compatible dictionary."""

    return {
        "version": ANSWER_RESULTS_VERSION,
        "evaluated_at": summary.evaluated_at.isoformat(),
        "metrics": {
            "total_questions": summary.total_questions,
            "answerable_questions": summary.answerable_questions,
            "abstention_questions": summary.abstention_questions,
            "mean_correctness": summary.mean_correctness,
            "mean_source_document_accuracy": summary.mean_source_document_accuracy,
            "abstention_accuracy": summary.abstention_accuracy,
            "behavior_accuracy": summary.behavior_accuracy,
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


def _require_object(
    value: object,
    expected_fields: set[str],
    field: str,
) -> dict[str, object]:
    """Validate a JSON object with an exact set of fields."""

    if not isinstance(value, dict) or set(value) != expected_fields:
        raise ValueError(f"Persisted answer results contain an invalid {field} object.")

    return value


def _require_score(
    value: object,
    field: str,
    *,
    nullable: bool = False,
) -> float | None:
    """Validate a normalized evaluation score."""

    if nullable and value is None:
        return None

    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0 <= value <= 1
    ):
        raise ValueError(f"Persisted answer results contain an invalid {field}.")

    return float(value)


def _require_behavior(value: object, field: str) -> ExpectedBehavior:
    """Validate an evaluation behavior value."""

    if not isinstance(value, str) or value not in EXPECTED_BEHAVIORS:
        raise ValueError(f"Persisted answer results contain an invalid {field}.")

    return value


def _parse_required_fact_result(data: object) -> RequiredFactResult:
    """Parse and validate a required fact result."""

    fields = {"fact", "matched"}
    item = _require_object(data, fields, "required fact result")

    fact = item["fact"]
    matched = item["matched"]

    if not isinstance(fact, str) or not fact.strip():
        raise ValueError("Persisted answer results contain an invalid fact.")

    if not isinstance(matched, bool):
        raise ValueError("Persisted answer results contain an invalid matched flag.")

    return RequiredFactResult(fact=fact, matched=matched)


def _parse_question_result(data: object) -> AnswerQuestionEvaluationResult:
    """Parse and validate one answer evaluation result."""

    fields = {
        "question_id",
        "answer",
        "expected_behavior",
        "actual_behavior",
        "correctness_score",
        "source_document_accuracy",
        "abstention_correct",
        "required_fact_results",
    }
    item = _require_object(data, fields, "question result")

    question_id = item["question_id"]
    answer = item["answer"]
    raw_facts = item["required_fact_results"]

    if not isinstance(question_id, str) or not question_id.strip():
        raise ValueError("Persisted answer results contain an invalid question ID.")

    if not isinstance(answer, str):
        raise ValueError("Persisted answer results contain an invalid answer.")

    if not isinstance(raw_facts, list):
        raise ValueError("Persisted required fact results must be a list.")

    abstention_correct = item["abstention_correct"]
    if abstention_correct is not None and not isinstance(abstention_correct, bool):
        raise ValueError("Persisted answer results contain an invalid abstention flag.")

    expected_behavior = _require_behavior(
        item["expected_behavior"],
        "expected behavior",
    )
    actual_behavior = _require_behavior(
        item["actual_behavior"],
        "actual behavior",
    )
    correctness = _require_score(
        item["correctness_score"],
        "correctness score",
        nullable=True,
    )
    source_accuracy = _require_score(
        item["source_document_accuracy"],
        "source document accuracy",
        nullable=True,
    )
    required_fact_results = tuple(
        _parse_required_fact_result(fact) for fact in raw_facts
    )

    if actual_behavior == "abstain" or expected_behavior == "abstain":
        if correctness is not None or source_accuracy is not None:
            raise ValueError(
                "Persisted answer results contain scores for an abstention case."
            )

        if required_fact_results:
            raise ValueError(
                "Persisted answer results contain required"
                " facts for an abstention case."
            )

    elif correctness is None or source_accuracy is None:
        raise ValueError(
            "Persisted answer results are missing scores for an answer case."
        )

    if expected_behavior == "abstain":
        if abstention_correct is None:
            raise ValueError(
                "Persisted abstention results are missing the abstention flag."
            )
    elif abstention_correct is not None:
        raise ValueError(
            "Persisted answer results contain an unexpected abstention flag."
        )

    return AnswerQuestionEvaluationResult(
        question_id=question_id,
        answer=answer,
        expected_behavior=expected_behavior,
        actual_behavior=actual_behavior,
        required_fact_results=required_fact_results,
        correctness_score=correctness,
        source_document_accuracy=source_accuracy,
        abstention_correct=abstention_correct,
    )


def _parse_metrics(data: object) -> dict[str, int | float]:
    """Parse and validate aggregate evaluation metrics."""

    fields = {
        "total_questions",
        "answerable_questions",
        "abstention_questions",
        "mean_correctness",
        "mean_source_document_accuracy",
        "abstention_accuracy",
        "behavior_accuracy",
    }
    metrics = _require_object(data, fields, "metrics")

    count_fields = (
        "total_questions",
        "answerable_questions",
        "abstention_questions",
    )
    counts: dict[str, int] = {}

    for field in count_fields:
        value = metrics[field]

        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"Persisted answer results contain an invalid {field}.")

        counts[field] = value

    if counts["total_questions"] != (
        counts["answerable_questions"] + counts["abstention_questions"]
    ):
        raise ValueError("Persisted answer result counts are inconsistent.")

    return {
        **counts,
        "mean_correctness": _require_score(
            metrics["mean_correctness"],
            "mean correctness",
        ),
        "mean_source_document_accuracy": _require_score(
            metrics["mean_source_document_accuracy"],
            "mean source document accuracy",
        ),
        "abstention_accuracy": _require_score(
            metrics["abstention_accuracy"],
            "abstention accuracy",
        ),
        "behavior_accuracy": _require_score(
            metrics["behavior_accuracy"],
            "behavior accuracy",
        ),
    }


def _validate_aggregate_metrics(
    metrics: dict[str, int | float],
    results: tuple[AnswerQuestionEvaluationResult, ...],
) -> None:
    """Validate aggregate metrics against individual question results."""

    def mean_metric(
        attribute: str,
        expected_behavior: str | None = None,
    ) -> float:
        values = [
            value
            for result in results
            if (
                expected_behavior is None
                or result.expected_behavior == expected_behavior
            )
            and (value := getattr(result, attribute)) is not None
        ]

        return sum(values) / len(values) if values else 0.0

    behavior_accuracy = (
        sum(result.expected_behavior == result.actual_behavior for result in results)
        / len(results)
        if results
        else 0.0
    )
    expected_metrics = {
        "mean_correctness": mean_metric("correctness_score"),
        "mean_source_document_accuracy": mean_metric("source_document_accuracy"),
        "abstention_accuracy": mean_metric(
            "abstention_correct",
            expected_behavior="abstain",
        ),
        "behavior_accuracy": behavior_accuracy,
    }

    if any(
        not math.isclose(metrics[field], expected, rel_tol=1e-9, abs_tol=1e-9)
        for field, expected in expected_metrics.items()
    ):
        raise ValueError("Persisted aggregate metrics do not match question results.")


def _parse_evaluated_at(value: object) -> datetime:
    """Parse and validate the evaluation timestamp."""

    if not isinstance(value, str):
        raise ValueError("Persisted answer results contain an invalid timestamp.")

    try:
        evaluated_at = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(
            "Persisted answer results contain an invalid timestamp."
        ) from exc

    if evaluated_at.tzinfo is None or evaluated_at.utcoffset() is None:
        raise ValueError("Persisted answer results timestamp must be timezone-aware.")

    return evaluated_at


def load_answer_results(path: Path) -> AnswerEvaluationSummary:
    """Load and validate persisted answer evaluation results."""

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("Persisted answer results could not be read.") from exc

    fields = {"version", "evaluated_at", "metrics", "results"}
    artifact = _require_object(data, fields, "artifact")

    version = artifact["version"]
    evaluated_at = _parse_evaluated_at(artifact["evaluated_at"])
    if (
        isinstance(version, bool)
        or not isinstance(version, int)
        or version != ANSWER_RESULTS_VERSION
    ):
        raise ValueError("Unsupported answer results version.")

    metrics = _parse_metrics(artifact["metrics"])
    raw_results = artifact["results"]

    if not isinstance(raw_results, list):
        raise ValueError("Persisted answer results must contain a results list.")

    results = tuple(_parse_question_result(item) for item in raw_results)
    answerable_count = sum(result.expected_behavior == "answer" for result in results)
    abstention_count = sum(result.expected_behavior == "abstain" for result in results)

    if len(results) != metrics["total_questions"]:
        raise ValueError("Persisted answer result count does not match metrics.")

    if (
        answerable_count != metrics["answerable_questions"]
        or abstention_count != metrics["abstention_questions"]
    ):
        raise ValueError(
            "Persisted answer result behavior counts do not match metrics."
        )

    question_ids = [result.question_id for result in results]
    if len(set(question_ids)) != len(question_ids):
        raise ValueError("Persisted answer results contain duplicate question IDs.")

    _validate_aggregate_metrics(metrics, results)

    return AnswerEvaluationSummary(
        evaluated_at=evaluated_at,
        total_questions=metrics["total_questions"],
        answerable_questions=metrics["answerable_questions"],
        abstention_questions=metrics["abstention_questions"],
        mean_correctness=metrics["mean_correctness"],
        mean_source_document_accuracy=metrics["mean_source_document_accuracy"],
        abstention_accuracy=metrics["abstention_accuracy"],
        behavior_accuracy=metrics["behavior_accuracy"],
        question_results=results,
    )
