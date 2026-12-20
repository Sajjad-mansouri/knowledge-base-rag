from tests.evaluation.answer_results import AnswerQuestionEvaluationResult


def format_answer_question_results(
    results: tuple[AnswerQuestionEvaluationResult, ...],
) -> str:
    """Format per-question answer evaluation results."""

    lines = [
        "Evaluation Method:",
        "- Correctness: Exact normalized phrase matching.",
        "- Source Document Accuracy: Expected document coverage.",
        "- Behavior: Structured generation behavior (answer or abstain).",
        "- Abstention Accuracy: Correct abstention decisions among "
        "expected abstention questions.",
        "",
        "Question Results:",
        "",
    ]

    for result in results:
        lines.append(
            f"{result.question_id}: "
            f"expected={result.expected_behavior}, "
            f"actual={result.actual_behavior}"
        )
        lines.append(f"  Answer: {result.answer}")

        if result.correctness_score is not None:
            lines.append(f"  Correctness: {result.correctness_score:.4f}")

        if result.source_document_accuracy is not None:
            lines.append(
                f"  Source Document Accuracy: {result.source_document_accuracy:.4f}"
            )

        if result.abstention_correct is not None:
            lines.append(f"  Abstention Correct: {result.abstention_correct}")

        for fact_result in result.required_fact_results:
            status = "matched" if fact_result.matched else "missing"
            lines.append(f"  Required Fact [{status}]: {fact_result.fact}")

        lines.append("")

    return "\n".join(lines).rstrip()
