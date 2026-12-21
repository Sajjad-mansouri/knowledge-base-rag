from evaluation.retrieval.reporting import format_question_results
from evaluation.retrieval.results import QuestionEvaluationResult


def test_formats_answerable_question_results() -> None:
    result = QuestionEvaluationResult(
        question_id="db_001",
        question_type="direct",
        retrieved_chunk_ids=("chunk-1", "chunk-2"),
        relevant_chunk_ids=frozenset({"chunk-1"}),
        expected_sections=frozenset({"ACID Properties", "Isolation Levels"}),
        retrieved_sections=(
            ("ACID Properties",),
            ("Isolation Levels",),
        ),
        recall_at_k=1.0,
        precision_at_k=0.5,
        reciprocal_rank=1.0,
        hit_rate_at_k=1.0,
        section_coverage_at_k=1.0,
    )

    report = format_question_results((result,))

    assert "Per-Question Results:" in report
    assert "[db_001] (direct)" in report
    assert "Recall@K: 1.0" in report
    assert "Precision@K: 0.5" in report
    assert "MRR: 1.0" in report
    assert "Hit Rate@K: 1.0" in report
    assert "Section Coverage@K: 1.0" in report
    assert "ACID Properties" in report
    assert "Isolation Levels" in report


def test_formats_unanswerable_question_results() -> None:
    result = QuestionEvaluationResult(
        question_id="db_006",
        question_type="unanswerable",
        retrieved_chunk_ids=("chunk-1",),
        relevant_chunk_ids=frozenset(),
        expected_sections=frozenset(),
        retrieved_sections=((),),
        recall_at_k=None,
        precision_at_k=None,
        reciprocal_rank=None,
        hit_rate_at_k=None,
        section_coverage_at_k=None,
    )

    report = format_question_results((result,))

    assert "[db_006] (unanswerable)" in report
    assert "Recall@K: None" in report
    assert "Precision@K: None" in report
    assert "MRR: None" in report


def test_formats_empty_results() -> None:
    report = format_question_results(())

    assert report == "\nPer-Question Results:"
