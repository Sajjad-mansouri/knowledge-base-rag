from dataclasses import dataclass
from datetime import datetime

from tests.evaluation.answer_dataset import ExpectedBehavior


@dataclass(frozen=True, slots=True)
class RequiredFactResult:
    """Evaluation result for one required fact."""

    fact: str
    matched: bool


@dataclass(frozen=True, slots=True)
class AnswerQuestionEvaluationResult:
    """Evaluation metrics and details for one answer."""

    question_id: str
    answer: str
    expected_behavior: ExpectedBehavior
    actual_behavior: ExpectedBehavior
    required_fact_results: tuple[RequiredFactResult, ...]
    correctness_score: float | None
    source_document_accuracy: float | None
    abstention_correct: bool | None


@dataclass(frozen=True, slots=True)
class AnswerEvaluationSummary:
    """Aggregated metrics for an answer evaluation run."""

    evaluated_at: datetime
    total_questions: int
    answerable_questions: int
    abstention_questions: int
    mean_correctness: float
    mean_source_document_accuracy: float
    behavior_accuracy: float
    abstention_accuracy: float
    question_results: tuple[AnswerQuestionEvaluationResult, ...]
