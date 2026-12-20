import pytest

from knowledge_base_rag.generation.schemas import RAGResponse, SourceReference
from knowledge_base_rag.generation.service import NO_CONTEXT_ANSWER
from tests.evaluation.answer_dataset import AnswerEvaluationCase
from tests.evaluation.answer_runner import evaluate_answer


def create_case(
    expected_behavior: str = "answer",
) -> AnswerEvaluationCase:
    if expected_behavior == "abstain":
        return AnswerEvaluationCase(
            question_id="q1",
            reference_answer=None,
            required_facts=(),
            expected_behavior="abstain",
            expected_source_documents=(),
        )

    return AnswerEvaluationCase(
        question_id="q1",
        reference_answer="Transactions guarantee atomicity and consistency.",
        required_facts=("atomicity", "consistency"),
        expected_behavior="answer",
        expected_source_documents=("database_transactions.md",),
    )


def create_source(filename: str = "database_transactions.docx") -> SourceReference:
    from uuid import uuid4

    return SourceReference(
        chunk_id=uuid4(),
        document_id=uuid4(),
        filename=filename,
        chunk_index=0,
        page_number=None,
        similarity=0.95,
    )


def test_evaluates_answer_with_all_required_facts_and_sources() -> None:
    case = create_case()
    response = RAGResponse(
        answer="Transactions guarantee atomicity and consistency.",
        behavior="answer",
        sources=(create_source(),),
    )

    result = evaluate_answer(case, response)

    assert result.question_id == "q1"
    assert result.answer == response.answer
    assert result.expected_behavior == "answer"
    assert result.actual_behavior == "answer"
    assert result.correctness_score == 1.0
    assert result.source_document_accuracy == 1.0
    assert result.abstention_correct is None
    assert all(item.matched for item in result.required_fact_results)


def test_calculates_partial_correctness_score() -> None:
    case = create_case()
    response = RAGResponse(
        answer="Transactions guarantee atomicity.",
        behavior="answer",
        sources=(create_source(),),
    )

    result = evaluate_answer(case, response)

    assert result.answer == response.answer
    assert result.correctness_score == 0.5
    assert tuple(item.matched for item in result.required_fact_results) == (
        True,
        False,
    )


def test_calculates_partial_source_document_accuracy() -> None:
    case = AnswerEvaluationCase(
        question_id="q1",
        reference_answer="Reference answer.",
        required_facts=("atomicity",),
        expected_behavior="answer",
        expected_source_documents=(
            "database_transactions.md",
            "redis_and_caching.md",
        ),
    )
    response = RAGResponse(
        answer="Transactions guarantee atomicity.",
        behavior="answer",
        sources=(create_source(),),
    )

    result = evaluate_answer(case, response)

    assert result.answer == response.answer
    assert result.source_document_accuracy == 0.5


def test_ignores_additional_cited_documents() -> None:
    case = create_case()
    response = RAGResponse(
        answer="Transactions guarantee atomicity and consistency.",
        behavior="answer",
        sources=(
            create_source(),
            create_source("distributed_systems.docx"),
        ),
    )

    result = evaluate_answer(case, response)

    assert result.answer == response.answer
    assert result.source_document_accuracy == 1.0


def test_evaluates_controlled_no_context_response_as_abstention() -> None:
    case = create_case("abstain")
    response = RAGResponse(
        answer=NO_CONTEXT_ANSWER,
        behavior="abstain",
        sources=(),
    )

    result = evaluate_answer(case, response)

    assert result.answer == response.answer
    assert result.actual_behavior == "abstain"
    assert result.correctness_score is None
    assert result.source_document_accuracy is None
    assert result.required_fact_results == ()
    assert result.abstention_correct is True


def test_evaluates_abstention_with_sources() -> None:
    case = create_case("abstain")
    response = RAGResponse(
        answer="The available sources do not contain sufficient evidence.",
        behavior="abstain",
        sources=(create_source(),),
    )

    result = evaluate_answer(case, response)

    assert result.actual_behavior == "abstain"
    assert result.abstention_correct is True
    assert result.correctness_score is None
    assert result.source_document_accuracy is None
    assert result.required_fact_results == ()


def test_detects_incorrect_abstention_for_answerable_question() -> None:
    case = create_case()
    response = RAGResponse(
        answer=NO_CONTEXT_ANSWER,
        behavior="abstain",
        sources=(),
    )

    result = evaluate_answer(case, response)

    assert result.answer == response.answer
    assert result.actual_behavior == "abstain"
    assert result.correctness_score is None
    assert result.source_document_accuracy is None
    assert result.abstention_correct is False


def test_detects_answer_when_abstention_was_expected() -> None:
    case = create_case("abstain")
    response = RAGResponse(
        answer="Some unsupported answer.",
        behavior="answer",
        sources=(create_source(),),
    )

    result = evaluate_answer(case, response)

    assert result.answer == response.answer
    assert result.actual_behavior == "answer"
    assert result.correctness_score is None
    assert result.source_document_accuracy is None
    assert result.abstention_correct is False


@pytest.mark.parametrize(
    "response",
    [
        RAGResponse(
            answer="Generated answer.",
            behavior="answer",
            sources=(),
        ),
    ],
)
def test_rejects_inconsistent_rag_responses(response: RAGResponse) -> None:
    case = create_case()

    with pytest.raises(ValueError, match="inconsistent"):
        evaluate_answer(case, response)
