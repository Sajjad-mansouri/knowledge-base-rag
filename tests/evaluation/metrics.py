def recall_at_k(
    retrieved_ids: tuple[str, ...],
    relevant_ids: frozenset[str],
    k: int,
) -> float:
    """Calculate Recall@K for a ranked list of retrieved chunk IDs."""

    if k <= 0:
        raise ValueError("K must be greater than 0.")

    if not relevant_ids:
        return 0.0

    retrieved_at_k = retrieved_ids[:k]
    relevant_retrieved = set(retrieved_at_k) & relevant_ids

    return len(relevant_retrieved) / len(relevant_ids)


def precision_at_k(
    retrieved_ids: tuple[str, ...],
    relevant_ids: frozenset[str],
    k: int,
) -> float:
    """Calculate Precision@K for a ranked list of retrieved chunk IDs."""

    if k <= 0:
        raise ValueError("K must be greater than 0.")

    retrieved_at_k = retrieved_ids[:k]
    relevant_retrieved = set(retrieved_at_k) & relevant_ids

    return len(relevant_retrieved) / k


def reciprocal_rank(
    retrieved_ids: tuple[str, ...],
    relevant_ids: frozenset[str],
    k: int | None = None,
) -> float:
    """Calculate Reciprocal Rank for the first relevant retrieved chunk."""

    if k is not None and k <= 0:
        raise ValueError("K must be greater than 0.")

    retrieved_at_k = retrieved_ids if k is None else retrieved_ids[:k]

    for rank, chunk_id in enumerate(retrieved_at_k, start=1):
        if chunk_id in relevant_ids:
            return 1.0 / rank

    return 0.0


def mean_reciprocal_rank(
    ranked_results: tuple[
        tuple[tuple[str, ...], frozenset[str]],
        ...,
    ],
    k: int | None = None,
) -> float:
    """Calculate Mean Reciprocal Rank across multiple evaluation questions."""

    if not ranked_results:
        return 0.0

    reciprocal_ranks = (
        reciprocal_rank(retrieved_ids, relevant_ids, k)
        for retrieved_ids, relevant_ids in ranked_results
    )

    return sum(reciprocal_ranks) / len(ranked_results)


def hit_rate_at_k(
    ranked_results: tuple[
        tuple[tuple[str, ...], frozenset[str]],
        ...,
    ],
    k: int,
) -> float:
    """Calculate HitRate@K across multiple evaluation questions."""

    if k <= 0:
        raise ValueError("K must be greater than 0.")

    if not ranked_results:
        return 0.0

    hits = sum(
        bool(set(retrieved_ids[:k]) & relevant_ids)
        for retrieved_ids, relevant_ids in ranked_results
    )

    return hits / len(ranked_results)


def section_coverage_at_k(
    retrieved_sections: tuple[tuple[str, ...], ...],
    expected_sections: frozenset[str],
    k: int,
) -> float:
    """Calculate the proportion of expected sections covered by top-K results."""

    if k <= 0:
        raise ValueError("K must be greater than 0.")

    if not expected_sections:
        return 0.0

    retrieved_at_k = retrieved_sections[:k]

    covered_sections = {
        section for result_sections in retrieved_at_k for section in result_sections
    }

    relevant_sections = covered_sections & expected_sections

    return len(relevant_sections) / len(expected_sections)
