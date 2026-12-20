import pytest

from tests.evaluation.answer_metrics import (
    abstention_correct,
    correctness_score,
    source_document_accuracy,
)

# Correctness Score


def test_correctness_returns_one_when_all_facts_are_matched() -> None:
    assert correctness_score((True, True, True)) == 1.0


def test_correctness_returns_partial_score() -> None:
    assert correctness_score((True, False, True)) == pytest.approx(2 / 3)


def test_correctness_returns_zero_when_no_facts_are_matched() -> None:
    assert correctness_score((False, False)) == 0.0


def test_correctness_returns_zero_for_empty_facts() -> None:
    assert correctness_score(()) == 0.0


# Source Document Accuracy


def test_source_accuracy_returns_one_when_all_expected_documents_are_cited() -> None:
    expected = frozenset({"database_transactions.md", "redis_and_caching.md"})
    cited = frozenset({"database_transactions.md", "redis_and_caching.md"})

    assert source_document_accuracy(expected, cited) == 1.0


def test_source_accuracy_returns_partial_score() -> None:
    expected = frozenset({"database_transactions.md", "redis_and_caching.md"})
    cited = frozenset({"database_transactions.md"})

    assert source_document_accuracy(expected, cited) == 0.5


def test_source_accuracy_returns_zero_when_no_expected_document_is_cited() -> None:
    expected = frozenset({"database_transactions.md"})
    cited = frozenset({"distributed_systems.md"})

    assert source_document_accuracy(expected, cited) == 0.0


def test_source_accuracy_ignores_additional_cited_documents() -> None:
    expected = frozenset({"database_transactions.md"})
    cited = frozenset(
        {
            "database_transactions.md",
            "distributed_systems.md",
        }
    )

    assert source_document_accuracy(expected, cited) == 1.0


def test_source_accuracy_returns_zero_for_empty_expected_documents() -> None:
    assert source_document_accuracy(frozenset(), frozenset()) == 0.0


# Abstention Accuracy


@pytest.mark.parametrize(
    ("expected", "actual", "result"),
    [
        ("answer", "answer", True),
        ("abstain", "abstain", True),
        ("answer", "abstain", False),
        ("abstain", "answer", False),
    ],
)
def test_abstention_correct_compares_expected_and_actual_behavior(
    expected: str,
    actual: str,
    result: bool,
) -> None:
    assert abstention_correct(expected, actual) is result
