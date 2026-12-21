"""Models for resumable semantic answer evaluation."""

from dataclasses import dataclass

from evaluation.semantic.results import SemanticQuestionResult


@dataclass(frozen=True, slots=True)
class SemanticAnswerCheckpoint:
    """Persisted results from completed semantic evaluation questions."""

    completed_results: tuple[SemanticQuestionResult, ...]
