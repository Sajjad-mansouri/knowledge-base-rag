from datetime import datetime
from typing import Protocol

from tests.evaluation.answer_dataset import (
    AnswerEvaluationDataset,
)
from tests.evaluation.answer_results import (
    AnswerEvaluationSummary,
)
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


async def evaluate_semantic_answers(
    *,
    answer_summary: AnswerEvaluationSummary,
    answer_dataset: AnswerEvaluationDataset,
    retrieval_dataset: EvaluationDataset,
    judge: SemanticAnswerJudge,
    evaluated_at: datetime,
) -> SemanticAnswerEvaluationSummary:
    """Evaluate persisted answers using a semantic judge."""

    answer_cases = {case.question_id: case for case in answer_dataset.answers}
    questions = {question.id: question for question in retrieval_dataset.questions}
    persisted_results = {
        result.question_id: result for result in answer_summary.question_results
    }

    expected_ids = set(answer_cases)
    if set(persisted_results) != expected_ids:
        raise ValueError(
            "Persisted answer results do not match the answer evaluation dataset."
        )

    if set(questions) != expected_ids:
        raise ValueError(
            "Retrieval questions do not match the answer evaluation dataset."
        )

    question_results = []

    for question_id, case in answer_cases.items():
        persisted = persisted_results[question_id]

        if persisted.expected_behavior != case.expected_behavior:
            raise ValueError(
                f"Expected behavior mismatch for question {question_id!r}."
            )

        if persisted.actual_behavior != case.expected_behavior:
            raise ValueError(f"Actual behavior mismatch for question {question_id!r}.")

        if persisted.actual_behavior == "abstain":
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

        if case.reference_answer is None:
            raise ValueError(
                f"Reference answer is missing for question {question_id!r}."
            )

        fact_results = await judge.evaluate(
            question=questions[question_id].question,
            reference_answer=case.reference_answer,
            answer=persisted.answer,
            required_facts=case.required_facts,
        )

        if len(fact_results) != len(case.required_facts):
            raise ValueError(
                f"Semantic judge returned an invalid number of facts "
                f"for question {question_id!r}."
            )

        if tuple(result.fact for result in fact_results) != case.required_facts:
            raise ValueError(
                f"Semantic judge returned mismatched facts "
                f"for question {question_id!r}."
            )

        supported_count = sum(result.verdict == "supported" for result in fact_results)
        not_supported_count = sum(
            result.verdict == "not_supported" for result in fact_results
        )
        uncertain_count = sum(result.verdict == "uncertain" for result in fact_results)

        question_results.append(
            SemanticQuestionResult(
                question_id=question_id,
                fact_results=fact_results,
                semantic_score=supported_count / len(fact_results),
                supported_count=supported_count,
                not_supported_count=not_supported_count,
                uncertain_count=uncertain_count,
            )
        )

    # Aggregation will be extracted into a dedicated module later.
    total_questions = len(question_results)
    answerable_questions = sum(
        case.expected_behavior == "answer" for case in answer_dataset.answers
    )
    abstention_questions = total_questions - answerable_questions

    scored_results = [
        result for result in question_results if result.semantic_score is not None
    ]

    mean_semantic_score = (
        sum(result.semantic_score for result in scored_results) / len(scored_results)
        if scored_results
        else 0.0
    )

    return SemanticAnswerEvaluationSummary(
        evaluated_at=evaluated_at,
        total_questions=total_questions,
        answerable_questions=answerable_questions,
        abstention_questions=abstention_questions,
        mean_semantic_score=mean_semantic_score,
        supported_facts=sum(result.supported_count for result in question_results),
        not_supported_facts=sum(
            result.not_supported_count for result in question_results
        ),
        uncertain_facts=sum(result.uncertain_count for result in question_results),
        question_results=tuple(question_results),
    )
