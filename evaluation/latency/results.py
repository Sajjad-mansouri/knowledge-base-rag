from dataclasses import dataclass
from datetime import datetime
from typing import Literal

LatencyStage = Literal[
    "retrieval",
    "context_building",
    "generation",
    "end_to_end",
]

LATENCY_STAGES = (
    "retrieval",
    "context_building",
    "generation",
    "end_to_end",
)

LatencyRunStatus = Literal["success", "failed"]


@dataclass(frozen=True, slots=True)
class LatencyQuestionResult:
    """Latency measurements for one evaluation question."""

    question_id: str
    status: LatencyRunStatus
    retrieval_ms: float | None
    context_building_ms: float | None
    generation_ms: float | None
    end_to_end_ms: float
    actual_behavior: Literal["answer", "abstain"] | None


@dataclass(frozen=True, slots=True)
class LatencyStatistics:
    """Aggregate latency statistics for one pipeline stage."""

    sample_count: int
    mean_ms: float | None
    median_ms: float | None
    p95_ms: float | None
    p99_ms: float | None


@dataclass(frozen=True, slots=True)
class LatencyEvaluationSummary:
    """Aggregated latency evaluation results."""

    started_at: datetime
    completed_at: datetime
    total_questions: int
    successful_questions: int
    failed_questions: int
    retrieval: LatencyStatistics
    context_building: LatencyStatistics
    generation: LatencyStatistics
    end_to_end: LatencyStatistics
    question_results: tuple[LatencyQuestionResult, ...]
