from collections.abc import Sequence

import pytest

from knowledge_base_rag.documents.chunking import (
    Tokenizer,
    chunk_document,
)
from knowledge_base_rag.documents.extraction import (
    ExtractedDocument,
    ExtractedPage,
)


class WhitespaceTokenizer:
    """Simple deterministic tokenizer for unit tests only."""

    def encode(self, text: str) -> list[int]:
        return list(range(len(text.split())))

    def decode(self, tokens: Sequence[int]) -> str:
        return " ".join(f"token-{token}" for token in tokens)


@pytest.fixture
def tokenizer() -> Tokenizer:
    return WhitespaceTokenizer()


def test_chunk_document_returns_empty_for_empty_document(
    tokenizer: Tokenizer,
) -> None:
    document = ExtractedDocument(pages=())

    assert chunk_document(document, tokenizer) == ()


def test_chunk_document_creates_single_chunk(
    tokenizer: Tokenizer,
) -> None:
    document = ExtractedDocument(pages=(ExtractedPage("one two three", page_number=1),))

    chunks = chunk_document(
        document,
        tokenizer,
        chunk_size=5,
        chunk_overlap=1,
    )

    assert len(chunks) == 1
    assert chunks[0].chunk_index == 0
    assert chunks[0].page_number == 1
    assert chunks[0].token_count == 3


def test_chunk_document_splits_long_text(
    tokenizer: Tokenizer,
) -> None:
    document = ExtractedDocument(
        pages=(ExtractedPage("one two three four five six", page_number=1),)
    )

    chunks = chunk_document(
        document,
        tokenizer,
        chunk_size=3,
        chunk_overlap=1,
    )

    assert len(chunks) == 3
    assert [chunk.token_count for chunk in chunks] == [3, 3, 2]
    assert [chunk.chunk_index for chunk in chunks] == [0, 1, 2]


def test_chunk_document_preserves_page_numbers(
    tokenizer: Tokenizer,
) -> None:
    document = ExtractedDocument(
        pages=(
            ExtractedPage("one two three", page_number=1),
            ExtractedPage("four five six", page_number=2),
        )
    )

    chunks = chunk_document(
        document,
        tokenizer,
        chunk_size=2,
        chunk_overlap=0,
    )

    assert [chunk.page_number for chunk in chunks] == [1, 1, 2, 2]


def test_chunk_document_uses_sequential_indexes_across_pages(
    tokenizer: Tokenizer,
) -> None:
    document = ExtractedDocument(
        pages=(
            ExtractedPage("one two", page_number=1),
            ExtractedPage("three four", page_number=2),
        )
    )

    chunks = chunk_document(
        document,
        tokenizer,
        chunk_size=1,
        chunk_overlap=0,
    )

    assert [chunk.chunk_index for chunk in chunks] == [0, 1, 2, 3]


def test_chunk_document_skips_empty_pages(
    tokenizer: Tokenizer,
) -> None:
    document = ExtractedDocument(
        pages=(
            ExtractedPage("", page_number=1),
            ExtractedPage("one two", page_number=2),
        )
    )

    chunks = chunk_document(
        document,
        tokenizer,
        chunk_size=5,
        chunk_overlap=0,
    )

    assert len(chunks) == 1
    assert chunks[0].page_number == 2


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [
        (0, 0),
        (-1, 0),
        (5, -1),
        (5, 5),
        (5, 6),
    ],
)
def test_chunk_document_rejects_invalid_chunk_configuration(
    tokenizer: Tokenizer,
    chunk_size: int,
    chunk_overlap: int,
) -> None:
    document = ExtractedDocument(pages=(ExtractedPage("one two three", page_number=1),))

    with pytest.raises(ValueError):
        chunk_document(
            document,
            tokenizer,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
