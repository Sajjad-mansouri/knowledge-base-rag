from tests.evaluation.semantic_answer_checkpoint import (
    SemanticAnswerCheckpoint,
)
from tests.evaluation.semantic_answer_results import (
    SemanticFactResult,
    SemanticQuestionResult,
)


def test_creates_checkpoint_with_completed_results() -> None:
    result = SemanticQuestionResult(
        question_id="db_001",
        fact_results=(
            SemanticFactResult(
                fact="Atomicity",
                verdict="supported",
                reason="The answer explains all-or-nothing execution.",
            ),
        ),
        semantic_score=1.0,
        supported_count=1,
        not_supported_count=0,
        uncertain_count=0,
    )

    checkpoint = SemanticAnswerCheckpoint(completed_results=(result,))

    assert checkpoint.completed_results == (result,)


def test_creates_empty_checkpoint() -> None:
    checkpoint = SemanticAnswerCheckpoint(completed_results=())

    assert checkpoint.completed_results == ()
