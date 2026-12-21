"""Format retrieval evaluation reports."""

from evaluation.retrieval.results import QuestionEvaluationResult


def format_question_results(
    results: tuple[QuestionEvaluationResult, ...],
) -> str:
    """Format per-question retrieval evaluation results."""

    lines = ["\nPer-Question Results:"]

    for result in results:
        lines.extend(
            [
                "",
                f"[{result.question_id}] ({result.question_type})",
                f"  Recall@K: {result.recall_at_k}",
                f"  Precision@K: {result.precision_at_k}",
                f"  MRR: {result.reciprocal_rank}",
                f"  Hit Rate@K: {result.hit_rate_at_k}",
                f"  Section Coverage@K: {result.section_coverage_at_k}",
                f"  Expected sections: {sorted(result.expected_sections)}",
                f"  Retrieved sections: {result.retrieved_sections}",
            ]
        )

    return "\n".join(lines)
