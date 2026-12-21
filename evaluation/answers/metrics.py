def correctness_score(
    required_facts: tuple[bool, ...],
) -> float:
    """Calculate the proportion of required facts matched by an answer."""

    if not required_facts:
        return 0.0

    return sum(required_facts) / len(required_facts)


def source_document_accuracy(
    expected_documents: frozenset[str],
    cited_documents: frozenset[str],
) -> float:
    """Calculate the proportion of expected source documents cited."""

    if not expected_documents:
        return 0.0

    matched_documents = expected_documents & cited_documents

    return len(matched_documents) / len(expected_documents)


def abstention_correct(
    expected_behavior: str,
    actual_behavior: str,
) -> bool:
    """Check whether the actual answer behavior matches the expected behavior."""

    return expected_behavior == actual_behavior
