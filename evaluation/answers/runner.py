from evaluation.answers.dataset import AnswerEvaluationCase
from evaluation.answers.matching import match_required_facts
from evaluation.answers.metrics import (
    abstention_correct,
    correctness_score,
    source_document_accuracy,
)
from evaluation.answers.results import (
    AnswerQuestionEvaluationResult,
    RequiredFactResult,
)
from knowledge_base_rag.generation.schemas import RAGResponse


def evaluate_answer(
    case: AnswerEvaluationCase,
    response: RAGResponse,
) -> AnswerQuestionEvaluationResult:
    """Evaluate one RAG response against its answer evaluation case."""

    is_abstention = response.behavior == "abstain"

    if not is_abstention and not response.sources:
        raise ValueError("RAG response is inconsistent.")

    actual_behavior = "abstain" if is_abstention else "answer"

    if actual_behavior == "abstain":
        return AnswerQuestionEvaluationResult(
            question_id=case.question_id,
            answer=response.answer,
            expected_behavior=case.expected_behavior,
            actual_behavior=actual_behavior,
            required_fact_results=(),
            correctness_score=None,
            source_document_accuracy=None,
            abstention_correct=abstention_correct(
                case.expected_behavior,
                actual_behavior,
            ),
        )
    if case.expected_behavior == "abstain":
        return AnswerQuestionEvaluationResult(
            question_id=case.question_id,
            answer=response.answer,
            expected_behavior=case.expected_behavior,
            actual_behavior=actual_behavior,
            required_fact_results=(),
            correctness_score=None,
            source_document_accuracy=None,
            abstention_correct=False,
        )
    matched_facts = match_required_facts(
        response.answer,
        case.required_facts,
    )

    required_fact_results = tuple(
        RequiredFactResult(fact=fact, matched=matched)
        for fact, matched in zip(case.required_facts, matched_facts, strict=True)
    )

    expected_documents = frozenset(case.expected_source_documents)
    cited_documents = frozenset(
        source.filename.removesuffix(".docx") + ".md"
        if source.filename.endswith(".docx")
        else source.filename
        for source in response.sources
    )

    return AnswerQuestionEvaluationResult(
        question_id=case.question_id,
        answer=response.answer,
        expected_behavior=case.expected_behavior,
        actual_behavior=actual_behavior,
        required_fact_results=required_fact_results,
        correctness_score=correctness_score(matched_facts),
        source_document_accuracy=source_document_accuracy(
            expected_documents,
            cited_documents,
        ),
        abstention_correct=None,
    )
