from dataclasses import dataclass
from datetime import datetime
from typing import Literal

SemanticFactVerdict = Literal["supported", "not_supported", "uncertain"]
SEMANTIC_FACT_VERDICTS = frozenset({"supported", "not_supported", "uncertain"})


@dataclass(frozen=True, slots=True)
class SemanticFactResult:
    """Semantic evaluation result for one required fact."""

    fact: str
    verdict: SemanticFactVerdict
    reason: str


@dataclass(frozen=True, slots=True)
class SemanticQuestionResult:
    """Semantic evaluation result for one answer."""

    question_id: str
    fact_results: tuple[SemanticFactResult, ...]
    semantic_score: float | None
    supported_count: int
    not_supported_count: int
    uncertain_count: int


@dataclass(frozen=True, slots=True)
class SemanticAnswerEvaluationSummary:
    """Aggregated results for a semantic answer evaluation run."""

    evaluated_at: datetime
    total_questions: int
    answerable_questions: int
    abstention_questions: int
    mean_semantic_score: float
    supported_facts: int
    not_supported_facts: int
    uncertain_facts: int
    question_results: tuple[SemanticQuestionResult, ...]
