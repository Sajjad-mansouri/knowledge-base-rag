"""Persist semantic answer evaluation results."""

import json
import math
from datetime import datetime
from pathlib import Path

from tests.evaluation.semantic_answer_checkpoint import (
    SemanticAnswerCheckpoint,
)
from tests.evaluation.semantic_answer_results import (
    SEMANTIC_FACT_VERDICTS,
    SemanticAnswerEvaluationSummary,
    SemanticFactResult,
    SemanticQuestionResult,
)

SEMANTIC_ANSWER_RESULTS_VERSION = 1


def _require_object(
    value: object,
    fields: set[str],
    name: str,
) -> dict[str, object]:
    """Validate an object with an exact set of fields."""

    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError(f"Persisted semantic results contain an invalid {name}.")

    return value


def _require_nonnegative_int(value: object, field: str) -> int:
    """Validate a non-negative integer."""

    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"Persisted semantic results contain an invalid {field}.")

    return value


def _require_score(
    value: object,
    field: str,
    *,
    nullable: bool = False,
) -> float | None:
    """Validate a normalized semantic evaluation score."""

    if nullable and value is None:
        return None

    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0 <= value <= 1
    ):
        raise ValueError(f"Persisted semantic results contain an invalid {field}.")

    return float(value)


def _parse_evaluated_at(value: object) -> datetime:
    """Parse a timezone-aware evaluation timestamp."""

    if not isinstance(value, str):
        raise ValueError("Persisted semantic results contain an invalid timestamp.")

    try:
        evaluated_at = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(
            "Persisted semantic results contain an invalid timestamp."
        ) from exc

    if evaluated_at.tzinfo is None or evaluated_at.utcoffset() is None:
        raise ValueError("Persisted semantic results contain a naive timestamp.")

    return evaluated_at


def _parse_fact_result(data: object) -> SemanticFactResult:
    """Parse and validate one semantic fact result."""

    fields = {"fact", "verdict", "reason"}
    item = _require_object(data, fields, "fact result")

    fact = item["fact"]
    verdict = item["verdict"]
    reason = item["reason"]

    if not isinstance(fact, str) or not fact.strip():
        raise ValueError("Persisted semantic results contain an invalid fact.")

    if not isinstance(verdict, str) or verdict not in SEMANTIC_FACT_VERDICTS:
        raise ValueError("Persisted semantic results contain an invalid verdict.")

    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("Persisted semantic results contain an invalid reason.")

    return SemanticFactResult(
        fact=fact,
        verdict=verdict,
        reason=reason,
    )


def _parse_question_result(data: object) -> SemanticQuestionResult:
    """Parse and validate one semantic question result."""

    fields = {
        "question_id",
        "fact_results",
        "semantic_score",
        "supported_count",
        "not_supported_count",
        "uncertain_count",
    }
    item = _require_object(data, fields, "question result")

    question_id = item["question_id"]
    raw_facts = item["fact_results"]

    if not isinstance(question_id, str) or not question_id.strip():
        raise ValueError("Persisted semantic results contain an invalid question ID.")

    if not isinstance(raw_facts, list):
        raise ValueError("Persisted semantic fact results must be a list.")

    fact_results = tuple(_parse_fact_result(fact) for fact in raw_facts)

    supported_count = _require_nonnegative_int(
        item["supported_count"],
        "supported count",
    )
    not_supported_count = _require_nonnegative_int(
        item["not_supported_count"],
        "not-supported count",
    )
    uncertain_count = _require_nonnegative_int(
        item["uncertain_count"],
        "uncertain count",
    )
    semantic_score = _require_score(
        item["semantic_score"],
        "semantic score",
        nullable=True,
    )

    actual_counts = {
        "supported": sum(fact.verdict == "supported" for fact in fact_results),
        "not_supported": sum(fact.verdict == "not_supported" for fact in fact_results),
        "uncertain": sum(fact.verdict == "uncertain" for fact in fact_results),
    }

    if (
        supported_count != actual_counts["supported"]
        or not_supported_count != actual_counts["not_supported"]
        or uncertain_count != actual_counts["uncertain"]
    ):
        raise ValueError("Persisted semantic results contain inconsistent fact counts.")

    if not fact_results:
        if semantic_score is not None or any(
            (supported_count, not_supported_count, uncertain_count)
        ):
            raise ValueError(
                "Persisted semantic results contain scores or counts without facts."
            )
    else:
        expected_score = supported_count / len(fact_results)
        if semantic_score is None or not math.isclose(
            semantic_score,
            expected_score,
        ):
            raise ValueError(
                "Persisted semantic results contain an inconsistent semantic score."
            )

    return SemanticQuestionResult(
        question_id=question_id,
        fact_results=fact_results,
        semantic_score=semantic_score,
        supported_count=supported_count,
        not_supported_count=not_supported_count,
        uncertain_count=uncertain_count,
    )


def _parse_metrics(
    data: object,
) -> dict[str, int | float]:
    """Parse and validate aggregate semantic evaluation metrics."""

    fields = {
        "total_questions",
        "answerable_questions",
        "abstention_questions",
        "mean_semantic_score",
        "supported_facts",
        "not_supported_facts",
        "uncertain_facts",
    }
    item = _require_object(data, fields, "metrics")

    total_questions = _require_nonnegative_int(
        item["total_questions"],
        "total questions",
    )
    answerable_questions = _require_nonnegative_int(
        item["answerable_questions"],
        "answerable questions",
    )
    abstention_questions = _require_nonnegative_int(
        item["abstention_questions"],
        "abstention questions",
    )

    if total_questions != answerable_questions + abstention_questions:
        raise ValueError(
            "Persisted semantic results contain inconsistent question counts."
        )

    return {
        "total_questions": total_questions,
        "answerable_questions": answerable_questions,
        "abstention_questions": abstention_questions,
        "mean_semantic_score": _require_score(
            item["mean_semantic_score"],
            "mean semantic score",
        ),
        "supported_facts": _require_nonnegative_int(
            item["supported_facts"],
            "supported facts",
        ),
        "not_supported_facts": _require_nonnegative_int(
            item["not_supported_facts"],
            "not-supported facts",
        ),
        "uncertain_facts": _require_nonnegative_int(
            item["uncertain_facts"],
            "uncertain facts",
        ),
    }


def _serialize_summary(
    summary: SemanticAnswerEvaluationSummary,
) -> dict[str, object]:
    """Convert semantic evaluation results to a JSON-compatible dictionary."""

    return {
        "version": SEMANTIC_ANSWER_RESULTS_VERSION,
        "evaluated_at": summary.evaluated_at.isoformat(),
        "metrics": {
            "total_questions": summary.total_questions,
            "answerable_questions": summary.answerable_questions,
            "abstention_questions": summary.abstention_questions,
            "mean_semantic_score": summary.mean_semantic_score,
            "supported_facts": summary.supported_facts,
            "not_supported_facts": summary.not_supported_facts,
            "uncertain_facts": summary.uncertain_facts,
        },
        "results": [
            {
                "question_id": result.question_id,
                "fact_results": [
                    {
                        "fact": fact_result.fact,
                        "verdict": fact_result.verdict,
                        "reason": fact_result.reason,
                    }
                    for fact_result in result.fact_results
                ],
                "semantic_score": result.semantic_score,
                "supported_count": result.supported_count,
                "not_supported_count": result.not_supported_count,
                "uncertain_count": result.uncertain_count,
            }
            for result in summary.question_results
        ],
    }


def save_semantic_answer_results(
    path: Path,
    summary: SemanticAnswerEvaluationSummary,
) -> None:
    """Atomically save semantic answer evaluation results."""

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


def load_semantic_answer_results(
    path: Path,
) -> SemanticAnswerEvaluationSummary:
    """Load and validate persisted semantic answer evaluation results."""

    try:
        artifact = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("Unable to read persisted semantic answer results.") from exc

    fields = {"version", "evaluated_at", "metrics", "results"}
    data = _require_object(artifact, fields, "artifact")

    version = data["version"]
    if (
        isinstance(version, bool)
        or not isinstance(version, int)
        or version != SEMANTIC_ANSWER_RESULTS_VERSION
    ):
        raise ValueError("Unsupported semantic answer results version.")

    evaluated_at = _parse_evaluated_at(data["evaluated_at"])
    metrics = _parse_metrics(data["metrics"])

    raw_results = data["results"]
    if not isinstance(raw_results, list):
        raise ValueError("Persisted semantic question results must be a list.")

    question_results = tuple(_parse_question_result(result) for result in raw_results)

    question_ids = [result.question_id for result in question_results]
    if len(question_ids) != len(set(question_ids)):
        raise ValueError("Persisted semantic results contain duplicate question IDs.")

    if len(question_results) != metrics["total_questions"]:
        raise ValueError(
            "Persisted semantic results contain inconsistent question counts."
        )

    answerable_questions = sum(
        result.semantic_score is not None for result in question_results
    )
    abstention_questions = len(question_results) - answerable_questions

    if (
        answerable_questions != metrics["answerable_questions"]
        or abstention_questions != metrics["abstention_questions"]
    ):
        raise ValueError(
            "Persisted semantic results contain inconsistent question counts."
        )

    supported_facts = sum(result.supported_count for result in question_results)
    not_supported_facts = sum(result.not_supported_count for result in question_results)
    uncertain_facts = sum(result.uncertain_count for result in question_results)

    answerable_results = [
        result for result in question_results if result.semantic_score is not None
    ]
    expected_mean_score = (
        sum(
            result.semantic_score
            for result in answerable_results
            if result.semantic_score is not None
        )
        / len(answerable_results)
        if answerable_results
        else 0.0
    )

    if (
        supported_facts != metrics["supported_facts"]
        or not_supported_facts != metrics["not_supported_facts"]
        or uncertain_facts != metrics["uncertain_facts"]
        or not math.isclose(
            expected_mean_score,
            metrics["mean_semantic_score"],
        )
    ):
        raise ValueError(
            "Persisted semantic results contain inconsistent aggregate metrics."
        )
    return SemanticAnswerEvaluationSummary(
        evaluated_at=evaluated_at,
        total_questions=metrics["total_questions"],
        answerable_questions=answerable_questions,
        abstention_questions=abstention_questions,
        mean_semantic_score=metrics["mean_semantic_score"],
        supported_facts=metrics["supported_facts"],
        not_supported_facts=metrics["not_supported_facts"],
        uncertain_facts=metrics["uncertain_facts"],
        question_results=question_results,
    )


def save_semantic_answer_checkpoint(
    path: Path,
    checkpoint: SemanticAnswerCheckpoint,
) -> None:
    """Atomically save completed semantic evaluation results."""

    question_ids = [result.question_id for result in checkpoint.completed_results]
    if len(question_ids) != len(set(question_ids)):
        raise ValueError("Checkpoint contains duplicate question IDs.")

    data = {
        "version": SEMANTIC_ANSWER_RESULTS_VERSION,
        "results": [
            {
                "question_id": result.question_id,
                "fact_results": [
                    {
                        "fact": fact.fact,
                        "verdict": fact.verdict,
                        "reason": fact.reason,
                    }
                    for fact in result.fact_results
                ],
                "semantic_score": result.semantic_score,
                "supported_count": result.supported_count,
                "not_supported_count": result.not_supported_count,
                "uncertain_count": result.uncertain_count,
            }
            for result in checkpoint.completed_results
        ],
    }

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


def load_semantic_answer_checkpoint(
    path: Path,
) -> SemanticAnswerCheckpoint:
    """Load and validate completed semantic evaluation results."""

    try:
        artifact = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("Unable to read semantic answer checkpoint.") from exc

    data = _require_object(
        artifact,
        {"version", "results"},
        "checkpoint",
    )

    version = data["version"]
    if (
        isinstance(version, bool)
        or not isinstance(version, int)
        or version != SEMANTIC_ANSWER_RESULTS_VERSION
    ):
        raise ValueError("Unsupported semantic answer checkpoint version.")

    raw_results = data["results"]
    if not isinstance(raw_results, list):
        raise ValueError("Checkpoint question results must be a list.")

    results = tuple(_parse_question_result(item) for item in raw_results)
    question_ids = [result.question_id for result in results]

    if len(question_ids) != len(set(question_ids)):
        raise ValueError("Checkpoint contains duplicate question IDs.")

    return SemanticAnswerCheckpoint(completed_results=results)
