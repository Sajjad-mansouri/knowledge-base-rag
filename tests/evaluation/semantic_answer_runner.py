from collections.abc import Callable
from datetime import datetime
from typing import Protocol

from tests.evaluation.answer_dataset import AnswerEvaluationDataset
from tests.evaluation.answer_results import AnswerEvaluationSummary
from tests.evaluation.dataset import EvaluationDataset
from tests.evaluation.semantic_answer_results import (
    SemanticAnswerEvaluationSummary,
    SemanticFactResult,
    SemanticQuestionResult,
)


class SemanticAnswerJudge(Protocol):
    """Protocol for evaluating generated answers semantically."""

    async def evaluate(
        self,
        *,
        question: str,
        reference_answer: str,
        answer: str,
        required_facts: tuple[str, ...],
    ) -> tuple[SemanticFactResult, ...]:
        """Evaluate all required facts in one request."""
        ...


CheckpointCallback = Callable[[tuple[SemanticQuestionResult, ...]], None]


async def evaluate_semantic_answers(
    *,
    answer_summary: AnswerEvaluationSummary,
    answer_dataset: AnswerEvaluationDataset,
    retrieval_dataset: EvaluationDataset,
    judge: SemanticAnswerJudge,
    evaluated_at: datetime,
    completed_results: tuple[SemanticQuestionResult, ...] = (),
    checkpoint_callback: CheckpointCallback | None = None,
) -> SemanticAnswerEvaluationSummary:
    """Evaluate persisted answers using a semantic judge."""

    retrieval_questions = {
        question.id: question for question in retrieval_dataset.questions
    }

    answer_cases = {case.question_id: case for case in answer_dataset.answers}

    answer_results = {
        result.question_id: result for result in answer_summary.question_results
    }

    if set(answer_results) != set(answer_cases):
        raise ValueError(
            "Persisted answer results must match answer dataset question IDs."
        )

    missing_retrieval_questions = set(answer_cases) - set(retrieval_questions)

    if missing_retrieval_questions:
        raise ValueError(
            "Retrieval questions are missing for answer dataset question IDs: "
            f"{sorted(missing_retrieval_questions)}."
        )

    completed_by_id: dict[str, SemanticQuestionResult] = {}

    for result in completed_results:
        if result.question_id not in answer_cases:
            raise ValueError(
                f"Checkpoint contains unknown question IDs: {result.question_id}"
            )

        if result.question_id in completed_by_id:
            raise ValueError(
                f"Checkpoint contains duplicate question ID: {result.question_id}"
            )

        case = answer_cases[result.question_id]

        if case.expected_behavior == "abstain":
            raise ValueError(
                "Checkpoint must not contain semantic results for abstention cases."
            )

        if len(result.fact_results) != len(case.required_facts):
            raise ValueError(
                f"Checkpoint contains an invalid number of facts "
                f"for question {result.question_id}."
            )

        if tuple(item.fact for item in result.fact_results) != case.required_facts:
            raise ValueError(
                f"Checkpoint contains mismatched facts "
                f"for question {result.question_id}."
            )

        completed_by_id[result.question_id] = result

    for question_id, case in answer_cases.items():
        persisted_result = answer_results[question_id]

        if persisted_result.expected_behavior != case.expected_behavior:
            raise ValueError(f"Expected behavior mismatch for question {question_id}.")

        if persisted_result.actual_behavior != case.expected_behavior:
            raise ValueError(f"Actual behavior mismatch for question {question_id}.")

    results_by_id = dict(completed_by_id)
    question_results: list[SemanticQuestionResult] = []

    for question_id, case in answer_cases.items():
        if case.expected_behavior == "abstain":
            question_results.append(
                SemanticQuestionResult(
                    question_id=question_id,
                    fact_results=(),
                    semantic_score=None,
                    supported_count=0,
                    not_supported_count=0,
                    uncertain_count=0,
                )
            )
            continue

        if question_id in completed_by_id:
            question_results.append(completed_by_id[question_id])
            continue

        persisted_result = answer_results[question_id]
        retrieval_question = retrieval_questions[question_id]

        fact_results = await judge.evaluate(
            question=retrieval_question.question,
            reference_answer=case.reference_answer,
            answer=persisted_result.answer,
            required_facts=case.required_facts,
        )

        if len(fact_results) != len(case.required_facts):
            raise ValueError(
                f"Semantic judge returned an invalid number of facts "
                f"for question {question_id}."
            )

        if tuple(item.fact for item in fact_results) != case.required_facts:
            raise ValueError(
                f"Semantic judge returned mismatched facts for question {question_id}."
            )

        semantic_result = _build_question_result(
            question_id=question_id,
            fact_results=fact_results,
        )

        question_results.append(semantic_result)
        results_by_id[question_id] = semantic_result

        if checkpoint_callback is not None:
            checkpoint_callback(
                tuple(
                    results_by_id[item_id]
                    for item_id in answer_cases
                    if item_id in results_by_id
                )
            )

    return _build_summary(
        evaluated_at=evaluated_at,
        answer_dataset=answer_dataset,
        question_results=tuple(question_results),
    )


def _build_question_result(
    *,
    question_id: str,
    fact_results: tuple[SemanticFactResult, ...],
) -> SemanticQuestionResult:
    """Build a semantic result and calculate its metrics."""

    supported_count = sum(result.verdict == "supported" for result in fact_results)
    not_supported_count = sum(
        result.verdict == "not_supported" for result in fact_results
    )
    uncertain_count = sum(result.verdict == "uncertain" for result in fact_results)

    semantic_score = supported_count / len(fact_results) if fact_results else 0.0

    return SemanticQuestionResult(
        question_id=question_id,
        fact_results=fact_results,
        semantic_score=semantic_score,
        supported_count=supported_count,
        not_supported_count=not_supported_count,
        uncertain_count=uncertain_count,
    )


def _build_summary(
    *,
    evaluated_at: datetime,
    answer_dataset: AnswerEvaluationDataset,
    question_results: tuple[SemanticQuestionResult, ...],
) -> SemanticAnswerEvaluationSummary:
    """Aggregate semantic evaluation results."""

    answerable_questions = sum(
        case.expected_behavior == "answer" for case in answer_dataset.answers
    )

    abstention_questions = sum(
        case.expected_behavior == "abstain" for case in answer_dataset.answers
    )

    total_facts = sum(len(result.fact_results) for result in question_results)

    supported_facts = sum(result.supported_count for result in question_results)

    not_supported_facts = sum(result.not_supported_count for result in question_results)

    uncertain_facts = sum(result.uncertain_count for result in question_results)

    mean_semantic_score = supported_facts / total_facts if total_facts else 0.0

    return SemanticAnswerEvaluationSummary(
        evaluated_at=evaluated_at,
        total_questions=len(answer_dataset.answers),
        answerable_questions=answerable_questions,
        abstention_questions=abstention_questions,
        mean_semantic_score=mean_semantic_score,
        supported_facts=supported_facts,
        not_supported_facts=not_supported_facts,
        uncertain_facts=uncertain_facts,
        question_results=question_results,
    )
