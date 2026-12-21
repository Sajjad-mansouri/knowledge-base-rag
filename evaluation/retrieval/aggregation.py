from evaluation.retrieval.results import (
    EvaluationSummary,
    QuestionEvaluationResult,
)


def aggregate_results(
    results: tuple[QuestionEvaluationResult, ...],
) -> EvaluationSummary:
    """Aggregate per-question evaluation metrics into a summary."""

    total_questions = len(results)

    direct_questions = sum(result.question_type == "direct" for result in results)
    multi_hop_questions = sum(result.question_type == "multi_hop" for result in results)
    unanswerable_questions = sum(
        result.question_type == "unanswerable" for result in results
    )

    evaluated_results = tuple(
        result for result in results if result.question_type != "unanswerable"
    )

    evaluated_questions = len(evaluated_results)

    def mean_metric(attribute: str) -> float:
        values = [
            value
            for result in evaluated_results
            if (value := getattr(result, attribute)) is not None
        ]

        if not values:
            return 0.0

        return sum(values) / len(values)

    return EvaluationSummary(
        total_questions=total_questions,
        evaluated_questions=evaluated_questions,
        direct_questions=direct_questions,
        multi_hop_questions=multi_hop_questions,
        unanswerable_questions=unanswerable_questions,
        mean_recall_at_k=mean_metric("recall_at_k"),
        mean_precision_at_k=mean_metric("precision_at_k"),
        mean_reciprocal_rank=mean_metric("reciprocal_rank"),
        mean_hit_rate_at_k=mean_metric("hit_rate_at_k"),
        mean_section_coverage_at_k=mean_metric("section_coverage_at_k"),
        question_results=results,
    )
