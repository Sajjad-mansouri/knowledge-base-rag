from datetime import UTC, datetime
from unittest.mock import AsyncMock

import pytest

from tests.evaluation.answer_dataset import (
    AnswerEvaluationCase,
    AnswerEvaluationDataset,
)
from tests.evaluation.answer_results import (
    AnswerEvaluationSummary,
    AnswerQuestionEvaluationResult,
)
from tests.evaluation.dataset import (
    EvaluationDataset,
    EvaluationQuestion,
)
from tests.evaluation.semantic_answer_results import (
    SemanticFactResult,
    SemanticQuestionResult,
)
from tests.evaluation.semantic_answer_runner import evaluate_semantic_answers

EVALUATED_AT = datetime.now(UTC)


def create_datasets():
    answer_dataset = AnswerEvaluationDataset(
        version=1,
        description="Test dataset",
        answers=(
            AnswerEvaluationCase(
                question_id="db_001",
                reference_answer="ACID properties ensure transaction reliability.",
                required_facts=("Atomicity", "Consistency"),
                expected_behavior="answer",
                expected_source_documents=("database_transactions.md",),
            ),
            AnswerEvaluationCase(
                question_id="db_006",
                reference_answer=None,
                required_facts=(),
                expected_behavior="abstain",
                expected_source_documents=(),
            ),
        ),
    )

    retrieval_dataset = EvaluationDataset(
        version=1,
        description="Test dataset",
        questions=(
            EvaluationQuestion(
                id="db_001",
                question="What are ACID properties?",
                question_type="direct",
                expected_sections=("ACID",),
                expected_documents=("database_transactions.md",),
            ),
            EvaluationQuestion(
                id="db_006",
                question="What is an unsupported database feature?",
                question_type="unanswerable",
                expected_sections=(),
                expected_documents=(),
            ),
        ),
    )

    return answer_dataset, retrieval_dataset


def create_answer_summary(
    *,
    actual_behavior: str = "answer",
) -> AnswerEvaluationSummary:
    return AnswerEvaluationSummary(
        evaluated_at=EVALUATED_AT,
        total_questions=2,
        answerable_questions=1,
        abstention_questions=1,
        mean_correctness=0.5,
        mean_source_document_accuracy=1.0,
        behavior_accuracy=1.0,
        abstention_accuracy=1.0,
        question_results=(
            AnswerQuestionEvaluationResult(
                question_id="db_001",
                answer="Atomicity ensures all-or-nothing execution. "
                "Consistency preserves database constraints.",
                expected_behavior="answer",
                actual_behavior=actual_behavior,
                required_fact_results=(),
                correctness_score=0.5,
                source_document_accuracy=1.0,
                abstention_correct=None,
            ),
            AnswerQuestionEvaluationResult(
                question_id="db_006",
                answer="The available context does not contain this information.",
                expected_behavior="abstain",
                actual_behavior="abstain",
                required_fact_results=(),
                correctness_score=None,
                source_document_accuracy=None,
                abstention_correct=True,
            ),
        ),
    )


@pytest.mark.asyncio
async def test_evaluates_answerable_questions() -> None:
    answer_dataset, retrieval_dataset = create_datasets()
    judge = AsyncMock()
    judge.evaluate.return_value = (
        SemanticFactResult(
            fact="Atomicity",
            verdict="supported",
            reason="The answer explains all-or-nothing execution.",
        ),
        SemanticFactResult(
            fact="Consistency",
            verdict="not_supported",
            reason="The answer does not explain consistency.",
        ),
    )

    summary = await evaluate_semantic_answers(
        answer_summary=create_answer_summary(),
        answer_dataset=answer_dataset,
        retrieval_dataset=retrieval_dataset,
        judge=judge,
        evaluated_at=EVALUATED_AT,
    )

    judge.evaluate.assert_awaited_once_with(
        question="What are ACID properties?",
        reference_answer="ACID properties ensure transaction reliability.",
        answer=(
            "Atomicity ensures all-or-nothing execution. "
            "Consistency preserves database constraints."
        ),
        required_facts=("Atomicity", "Consistency"),
    )

    result = summary.question_results[0]

    assert result.semantic_score == 0.5
    assert result.supported_count == 1
    assert result.not_supported_count == 1
    assert result.uncertain_count == 0
    assert summary.mean_semantic_score == 0.5
    assert summary.total_questions == 2
    assert summary.answerable_questions == 1
    assert summary.abstention_questions == 1


@pytest.mark.asyncio
async def test_skips_judge_for_abstention_questions() -> None:
    answer_dataset, retrieval_dataset = create_datasets()
    judge = AsyncMock()
    judge.evaluate.return_value = (
        SemanticFactResult(
            fact="Atomicity",
            verdict="supported",
            reason="The answer explains all-or-nothing execution.",
        ),
        SemanticFactResult(
            fact="Consistency",
            verdict="supported",
            reason="The answer explains database consistency.",
        ),
    )

    summary = await evaluate_semantic_answers(
        answer_summary=create_answer_summary(),
        answer_dataset=answer_dataset,
        retrieval_dataset=retrieval_dataset,
        judge=judge,
        evaluated_at=EVALUATED_AT,
    )

    judge.evaluate.assert_awaited_once()

    abstention_result = summary.question_results[1]

    assert abstention_result.question_id == "db_006"
    assert abstention_result.fact_results == ()
    assert abstention_result.semantic_score is None
    assert abstention_result.supported_count == 0
    assert abstention_result.not_supported_count == 0
    assert abstention_result.uncertain_count == 0


@pytest.mark.asyncio
async def test_rejects_actual_behavior_mismatch() -> None:
    answer_dataset, retrieval_dataset = create_datasets()
    judge = AsyncMock()

    with pytest.raises(ValueError, match="Actual behavior mismatch"):
        await evaluate_semantic_answers(
            answer_summary=create_answer_summary(actual_behavior="abstain"),
            answer_dataset=answer_dataset,
            retrieval_dataset=retrieval_dataset,
            judge=judge,
            evaluated_at=EVALUATED_AT,
        )

    judge.evaluate.assert_not_awaited()


@pytest.mark.asyncio
async def test_rejects_missing_persisted_question() -> None:
    answer_dataset, retrieval_dataset = create_datasets()
    answer_summary = create_answer_summary()

    answer_summary = AnswerEvaluationSummary(
        evaluated_at=answer_summary.evaluated_at,
        total_questions=1,
        answerable_questions=1,
        abstention_questions=0,
        mean_correctness=0.5,
        mean_source_document_accuracy=1.0,
        behavior_accuracy=1.0,
        abstention_accuracy=0.0,
        question_results=answer_summary.question_results[:1],
    )

    judge = AsyncMock()

    with pytest.raises(ValueError, match="Persisted answer results"):
        await evaluate_semantic_answers(
            answer_summary=answer_summary,
            answer_dataset=answer_dataset,
            retrieval_dataset=retrieval_dataset,
            judge=judge,
            evaluated_at=EVALUATED_AT,
        )

    judge.evaluate.assert_not_awaited()


@pytest.mark.asyncio
async def test_rejects_missing_retrieval_question() -> None:
    answer_dataset, retrieval_dataset = create_datasets()
    retrieval_dataset = EvaluationDataset(
        version=1,
        description="Test dataset",
        questions=retrieval_dataset.questions[:1],
    )
    judge = AsyncMock()

    with pytest.raises(ValueError, match="Retrieval questions"):
        await evaluate_semantic_answers(
            answer_summary=create_answer_summary(),
            answer_dataset=answer_dataset,
            retrieval_dataset=retrieval_dataset,
            judge=judge,
            evaluated_at=EVALUATED_AT,
        )

    judge.evaluate.assert_not_awaited()


@pytest.mark.asyncio
async def test_rejects_invalid_judge_fact_count() -> None:
    answer_dataset, retrieval_dataset = create_datasets()
    judge = AsyncMock()
    judge.evaluate.return_value = (
        SemanticFactResult(
            fact="Atomicity",
            verdict="supported",
            reason="Supported.",
        ),
    )

    with pytest.raises(ValueError, match="invalid number of facts"):
        await evaluate_semantic_answers(
            answer_summary=create_answer_summary(),
            answer_dataset=answer_dataset,
            retrieval_dataset=retrieval_dataset,
            judge=judge,
            evaluated_at=EVALUATED_AT,
        )


@pytest.mark.asyncio
async def test_rejects_mismatched_judge_facts() -> None:
    answer_dataset, retrieval_dataset = create_datasets()
    judge = AsyncMock()
    judge.evaluate.return_value = (
        SemanticFactResult(
            fact="Wrong fact",
            verdict="supported",
            reason="Supported.",
        ),
        SemanticFactResult(
            fact="Consistency",
            verdict="supported",
            reason="Supported.",
        ),
    )

    with pytest.raises(ValueError, match="mismatched facts"):
        await evaluate_semantic_answers(
            answer_summary=create_answer_summary(),
            answer_dataset=answer_dataset,
            retrieval_dataset=retrieval_dataset,
            judge=judge,
            evaluated_at=EVALUATED_AT,
        )


@pytest.mark.asyncio
async def test_resumes_from_completed_results() -> None:
    answer_dataset, retrieval_dataset = create_datasets()
    judge = AsyncMock()

    completed_result = SemanticQuestionResult(
        question_id="db_001",
        fact_results=(
            SemanticFactResult(
                fact="Atomicity",
                verdict="supported",
                reason="The answer explains all-or-nothing execution.",
            ),
            SemanticFactResult(
                fact="Consistency",
                verdict="not_supported",
                reason="The answer does not explain consistency.",
            ),
        ),
        semantic_score=0.5,
        supported_count=1,
        not_supported_count=1,
        uncertain_count=0,
    )

    summary = await evaluate_semantic_answers(
        answer_summary=create_answer_summary(),
        answer_dataset=answer_dataset,
        retrieval_dataset=retrieval_dataset,
        judge=judge,
        evaluated_at=EVALUATED_AT,
        completed_results=(completed_result,),
    )

    judge.evaluate.assert_not_awaited()

    assert summary.question_results[0] == completed_result
    assert summary.question_results[1].question_id == "db_006"
    assert summary.mean_semantic_score == 0.5
    assert summary.total_questions == 2


@pytest.mark.asyncio
async def test_rejects_checkpoint_with_unknown_question_id() -> None:
    answer_dataset, retrieval_dataset = create_datasets()
    judge = AsyncMock()

    invalid_result = SemanticQuestionResult(
        question_id="unknown_001",
        fact_results=(),
        semantic_score=None,
        supported_count=0,
        not_supported_count=0,
        uncertain_count=0,
    )

    with pytest.raises(ValueError, match="unknown question IDs"):
        await evaluate_semantic_answers(
            answer_summary=create_answer_summary(),
            answer_dataset=answer_dataset,
            retrieval_dataset=retrieval_dataset,
            judge=judge,
            evaluated_at=EVALUATED_AT,
            completed_results=(invalid_result,),
        )

    judge.evaluate.assert_not_awaited()


@pytest.mark.asyncio
async def test_preserves_later_completed_results_in_checkpoint() -> None:
    answer_dataset, retrieval_dataset = create_datasets()

    later_case = AnswerEvaluationCase(
        question_id="db_002",
        reference_answer="Durability preserves committed transactions.",
        required_facts=("Durability",),
        expected_behavior="answer",
        expected_source_documents=("database_transactions.md",),
    )
    answer_dataset = AnswerEvaluationDataset(
        version=1,
        description="Test dataset",
        answers=(*answer_dataset.answers[:1], later_case, *answer_dataset.answers[1:]),
    )

    later_question = EvaluationQuestion(
        id="db_002",
        question="What does durability guarantee?",
        question_type="direct",
        expected_sections=("ACID",),
        expected_documents=("database_transactions.md",),
    )
    retrieval_dataset = EvaluationDataset(
        version=1,
        description="Test dataset",
        questions=(
            retrieval_dataset.questions[0],
            later_question,
            retrieval_dataset.questions[1],
        ),
    )

    later_result = SemanticQuestionResult(
        question_id="db_002",
        fact_results=(
            SemanticFactResult(
                fact="Durability",
                verdict="supported",
                reason="The answer explains durability.",
            ),
        ),
        semantic_score=1.0,
        supported_count=1,
        not_supported_count=0,
        uncertain_count=0,
    )

    judge = AsyncMock()
    judge.evaluate.return_value = (
        SemanticFactResult(
            fact="Atomicity",
            verdict="supported",
            reason="The answer explains atomicity.",
        ),
        SemanticFactResult(
            fact="Consistency",
            verdict="supported",
            reason="The answer explains consistency.",
        ),
    )

    saved_checkpoints = []

    def save_checkpoint(results):
        saved_checkpoints.append(results)

    original_summary = create_answer_summary()

    answer_summary = AnswerEvaluationSummary(
        evaluated_at=EVALUATED_AT,
        total_questions=3,
        answerable_questions=2,
        abstention_questions=1,
        mean_correctness=0.5,
        mean_source_document_accuracy=1.0,
        behavior_accuracy=1.0,
        abstention_accuracy=1.0,
        question_results=(
            original_summary.question_results[0],
            AnswerQuestionEvaluationResult(
                question_id="db_002",
                answer="Durability ensures committed transactions persist.",
                expected_behavior="answer",
                actual_behavior="answer",
                required_fact_results=(),
                correctness_score=1.0,
                source_document_accuracy=1.0,
                abstention_correct=None,
            ),
            original_summary.question_results[1],
        ),
    )
    summary = await evaluate_semantic_answers(
        answer_summary=answer_summary,
        answer_dataset=answer_dataset,
        retrieval_dataset=retrieval_dataset,
        judge=judge,
        evaluated_at=EVALUATED_AT,
        completed_results=(later_result,),
        checkpoint_callback=save_checkpoint,
    )

    assert len(saved_checkpoints) == 1
    assert {result.question_id for result in saved_checkpoints[0]} == {
        "db_001",
        "db_002",
    }
    assert later_result in saved_checkpoints[0]
    assert summary.question_results[1] == later_result
