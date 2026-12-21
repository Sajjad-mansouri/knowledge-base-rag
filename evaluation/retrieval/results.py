from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class QuestionEvaluationResult:
    """Evaluation metrics and retrieval details for one question."""

    question_id: str
    question_type: str
    retrieved_chunk_ids: tuple[str, ...]
    relevant_chunk_ids: frozenset[str]
    expected_sections: frozenset[str]
    retrieved_sections: tuple[tuple[str, ...], ...]
    recall_at_k: float | None
    precision_at_k: float | None
    reciprocal_rank: float | None
    hit_rate_at_k: float | None
    section_coverage_at_k: float | None


@dataclass(frozen=True, slots=True)
class EvaluationSummary:
    """Aggregated metrics for an evaluation run."""

    total_questions: int
    evaluated_questions: int
    direct_questions: int
    multi_hop_questions: int
    unanswerable_questions: int
    mean_recall_at_k: float
    mean_precision_at_k: float
    mean_reciprocal_rank: float
    mean_hit_rate_at_k: float
    mean_section_coverage_at_k: float
    question_results: tuple[QuestionEvaluationResult, ...]
