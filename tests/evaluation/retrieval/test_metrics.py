import pytest

from evaluation.retrieval.metrics import (
    hit_rate_at_k,
    mean_reciprocal_rank,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    section_coverage_at_k,
)

# Recall@K


def test_recall_returns_one_when_all_relevant_chunks_are_retrieved() -> None:
    retrieved_ids = ("chunk-1", "chunk-2", "chunk-3")
    relevant_ids = frozenset({"chunk-1", "chunk-3"})

    assert recall_at_k(retrieved_ids, relevant_ids, k=3) == 1.0


def test_recall_returns_partial_score_when_some_relevant_chunks_are_retrieved() -> None:
    retrieved_ids = ("chunk-1", "chunk-2", "chunk-3")
    relevant_ids = frozenset({"chunk-1", "chunk-4"})

    assert recall_at_k(retrieved_ids, relevant_ids, k=3) == 0.5


def test_recall_only_considers_results_within_k() -> None:
    retrieved_ids = ("chunk-1", "chunk-2", "chunk-3")
    relevant_ids = frozenset({"chunk-3"})

    assert recall_at_k(retrieved_ids, relevant_ids, k=2) == 0.0


def test_recall_returns_zero_when_no_relevant_chunks_exist() -> None:
    retrieved_ids = ("chunk-1", "chunk-2")

    assert recall_at_k(retrieved_ids, frozenset(), k=2) == 0.0


def test_recall_returns_zero_when_no_relevant_chunks_are_retrieved() -> None:
    retrieved_ids = ("chunk-1", "chunk-2")
    relevant_ids = frozenset({"chunk-3"})

    assert recall_at_k(retrieved_ids, relevant_ids, k=2) == 0.0


@pytest.mark.parametrize("k", [0, -1])
def test_recall_rejects_non_positive_k(k: int) -> None:
    with pytest.raises(ValueError, match="K must be greater than 0"):
        recall_at_k(("chunk-1",), frozenset({"chunk-1"}), k)


# Precision@K


def test_precision_returns_one_when_all_retrieved_chunks_are_relevant() -> None:
    retrieved_ids = ("chunk-1", "chunk-2", "chunk-3")
    relevant_ids = frozenset({"chunk-1", "chunk-2", "chunk-3"})

    assert precision_at_k(retrieved_ids, relevant_ids, k=3) == 1.0


def test_precision_returns_partial_score_when_some_chunks_are_relevant() -> None:
    retrieved_ids = ("chunk-1", "chunk-2", "chunk-3")
    relevant_ids = frozenset({"chunk-1", "chunk-3"})

    assert precision_at_k(retrieved_ids, relevant_ids, k=3) == pytest.approx(2 / 3)


def test_precision_uses_k_as_denominator_when_fewer_results_are_retrieved() -> None:
    retrieved_ids = ("chunk-1",)
    relevant_ids = frozenset({"chunk-1"})

    assert precision_at_k(retrieved_ids, relevant_ids, k=3) == pytest.approx(1 / 3)


def test_precision_returns_zero_when_no_relevant_chunks_are_retrieved() -> None:
    retrieved_ids = ("chunk-1", "chunk-2")
    relevant_ids = frozenset({"chunk-3"})

    assert precision_at_k(retrieved_ids, relevant_ids, k=2) == 0.0


@pytest.mark.parametrize("k", [0, -1])
def test_precision_rejects_non_positive_k(k: int) -> None:
    with pytest.raises(ValueError, match="K must be greater than 0"):
        precision_at_k(("chunk-1",), frozenset({"chunk-1"}), k)


# Reciprocal Rank


def test_reciprocal_rank_returns_one_when_first_result_is_relevant() -> None:
    retrieved_ids = ("chunk-1", "chunk-2", "chunk-3")
    relevant_ids = frozenset({"chunk-1", "chunk-3"})

    assert reciprocal_rank(retrieved_ids, relevant_ids) == 1.0


def test_reciprocal_rank_returns_reciprocal_of_first_relevant_rank() -> None:
    retrieved_ids = ("chunk-1", "chunk-2", "chunk-3")
    relevant_ids = frozenset({"chunk-3"})

    assert reciprocal_rank(retrieved_ids, relevant_ids) == pytest.approx(1 / 3)


def test_reciprocal_rank_ignores_relevant_results_after_k() -> None:
    retrieved_ids = ("chunk-1", "chunk-2", "chunk-3")
    relevant_ids = frozenset({"chunk-3"})

    assert reciprocal_rank(retrieved_ids, relevant_ids, k=2) == 0.0


def test_reciprocal_rank_returns_zero_when_no_relevant_result_exists() -> None:
    retrieved_ids = ("chunk-1", "chunk-2")
    relevant_ids = frozenset({"chunk-3"})

    assert reciprocal_rank(retrieved_ids, relevant_ids) == 0.0


def test_reciprocal_rank_returns_zero_for_empty_results() -> None:
    assert reciprocal_rank((), frozenset({"chunk-1"})) == 0.0


@pytest.mark.parametrize("k", [0, -1])
def test_reciprocal_rank_rejects_non_positive_k(k: int) -> None:
    with pytest.raises(ValueError, match="K must be greater than 0"):
        reciprocal_rank(("chunk-1",), frozenset({"chunk-1"}), k=k)


# Mean Reciprocal Rank


def test_mrr_calculates_mean_reciprocal_rank() -> None:
    ranked_results = (
        (("chunk-1", "chunk-2"), frozenset({"chunk-1"})),
        (("chunk-3", "chunk-4"), frozenset({"chunk-4"})),
    )

    assert mean_reciprocal_rank(ranked_results) == pytest.approx(0.75)


def test_mrr_includes_zero_scores_for_questions_without_relevant_results() -> None:
    ranked_results = (
        (("chunk-1", "chunk-2"), frozenset({"chunk-1"})),
        (("chunk-3", "chunk-4"), frozenset({"chunk-5"})),
    )

    assert mean_reciprocal_rank(ranked_results) == pytest.approx(0.5)


def test_mrr_returns_zero_for_empty_ranked_results() -> None:
    assert mean_reciprocal_rank(()) == 0.0


def test_mrr_applies_k_to_each_question() -> None:
    ranked_results = (
        (("chunk-1", "chunk-2"), frozenset({"chunk-2"})),
        (("chunk-3", "chunk-4"), frozenset({"chunk-3"})),
    )

    assert mean_reciprocal_rank(ranked_results, k=1) == pytest.approx(0.5)


@pytest.mark.parametrize("k", [0, -1])
def test_mrr_rejects_non_positive_k(k: int) -> None:
    ranked_results = ((("chunk-1",), frozenset({"chunk-1"})),)

    with pytest.raises(ValueError, match="K must be greater than 0"):
        mean_reciprocal_rank(ranked_results, k=k)


# HitRate@K


def test_hit_rate_calculates_proportion_of_questions_with_a_hit() -> None:
    ranked_results = (
        (("chunk-1", "chunk-2"), frozenset({"chunk-1"})),
        (("chunk-3", "chunk-4"), frozenset({"chunk-4"})),
        (("chunk-5", "chunk-6"), frozenset({"chunk-7"})),
    )

    assert hit_rate_at_k(ranked_results, k=2) == pytest.approx(2 / 3)


def test_hit_rate_returns_zero_when_no_question_has_a_relevant_result() -> None:
    ranked_results = (
        (("chunk-1", "chunk-2"), frozenset({"chunk-3"})),
        (("chunk-4", "chunk-5"), frozenset({"chunk-6"})),
    )

    assert hit_rate_at_k(ranked_results, k=2) == 0.0


def test_hit_rate_returns_zero_for_empty_ranked_results() -> None:
    assert hit_rate_at_k((), k=3) == 0.0


def test_hit_rate_only_considers_results_within_k() -> None:
    ranked_results = ((("chunk-1", "chunk-2", "chunk-3"), frozenset({"chunk-3"})),)

    assert hit_rate_at_k(ranked_results, k=2) == 0.0


@pytest.mark.parametrize("k", [0, -1])
def test_hit_rate_rejects_non_positive_k(k: int) -> None:
    with pytest.raises(ValueError, match="K must be greater than 0"):
        hit_rate_at_k((), k=k)


# Section Coverage@K


def test_section_coverage_returns_one_when_all_expected_sections_are_covered() -> None:
    retrieved_sections = (
        ("ACID Properties",),
        ("Isolation Levels",),
        ("Concurrency Control",),
    )
    expected_sections = frozenset(
        {
            "ACID Properties",
            "Isolation Levels",
            "Concurrency Control",
        }
    )

    assert (
        section_coverage_at_k(
            retrieved_sections,
            expected_sections,
            k=3,
        )
        == 1.0
    )


def test_section_coverage_returns_partial_score() -> None:
    retrieved_sections = (
        ("ACID Properties",),
        ("Isolation Levels",),
    )
    expected_sections = frozenset(
        {
            "ACID Properties",
            "Isolation Levels",
            "Concurrency Control",
        }
    )

    assert section_coverage_at_k(
        retrieved_sections,
        expected_sections,
        k=2,
    ) == pytest.approx(2 / 3)


def test_section_coverage_counts_duplicate_sections_only_once() -> None:
    retrieved_sections = (
        ("ACID Properties",),
        ("ACID Properties",),
        ("Isolation Levels",),
    )
    expected_sections = frozenset(
        {
            "ACID Properties",
            "Isolation Levels",
        }
    )

    assert (
        section_coverage_at_k(
            retrieved_sections,
            expected_sections,
            k=3,
        )
        == 1.0
    )


def test_section_coverage_allows_one_result_to_cover_multiple_sections() -> None:
    retrieved_sections = (("ACID Properties", "Isolation Levels"),)
    expected_sections = frozenset(
        {
            "ACID Properties",
            "Isolation Levels",
        }
    )

    assert (
        section_coverage_at_k(
            retrieved_sections,
            expected_sections,
            k=1,
        )
        == 1.0
    )


def test_section_coverage_ignores_sections_after_k() -> None:
    retrieved_sections = (
        ("ACID Properties",),
        ("Isolation Levels",),
        ("Concurrency Control",),
    )
    expected_sections = frozenset(
        {
            "ACID Properties",
            "Isolation Levels",
            "Concurrency Control",
        }
    )

    assert section_coverage_at_k(
        retrieved_sections,
        expected_sections,
        k=2,
    ) == pytest.approx(2 / 3)


def test_section_coverage_returns_zero_when_no_expected_sections_exist() -> None:
    assert (
        section_coverage_at_k(
            (("ACID Properties",),),
            frozenset(),
            k=1,
        )
        == 0.0
    )


def test_section_coverage_returns_zero_when_no_sections_are_retrieved() -> None:
    assert (
        section_coverage_at_k(
            (),
            frozenset({"ACID Properties"}),
            k=3,
        )
        == 0.0
    )


@pytest.mark.parametrize("k", [0, -1])
def test_section_coverage_rejects_non_positive_k(k: int) -> None:
    with pytest.raises(ValueError, match="K must be greater than 0"):
        section_coverage_at_k(
            (),
            frozenset({"ACID Properties"}),
            k,
        )
