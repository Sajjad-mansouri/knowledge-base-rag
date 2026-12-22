import pytest

from knowledge_base_rag.documents.chunking import (
    MAX_CHARACTER_CANDIDATES,
    _count_tokens,
    _find_chunk_end,
    _find_overlap_start,
    chunk_document,
)
from knowledge_base_rag.documents.extraction import (
    ExtractedDocument,
    ExtractedPage,
)


class FakeTokenCounter:
    """Deterministic asynchronous token counter for unit tests."""

    async def count_tokens(self, text: str) -> int:
        return len(text.split())


class NonMonotonicTokenCounter:
    """Simulate token counts that are not monotonic across prefixes."""

    async def count_tokens(self, text: str) -> int:
        counts = {
            "one": 1,
            "one two": 4,
            "one two three": 2,
        }
        return counts.get(text, 10)


@pytest.fixture
def token_counter() -> FakeTokenCounter:
    return FakeTokenCounter()


@pytest.mark.asyncio
async def test_chunk_document_returns_empty_for_empty_document(
    token_counter: FakeTokenCounter,
) -> None:
    document = ExtractedDocument(pages=())

    chunks = await chunk_document(document, token_counter)

    assert chunks == ()


@pytest.mark.asyncio
async def test_chunk_document_creates_single_chunk(
    token_counter: FakeTokenCounter,
) -> None:
    original_text = "one two three"
    document = ExtractedDocument(pages=(ExtractedPage(original_text, page_number=1),))

    chunks = await chunk_document(
        document,
        token_counter,
        chunk_size=5,
        chunk_overlap=1,
    )

    assert len(chunks) == 1
    assert chunks[0].content == original_text
    assert chunks[0].chunk_index == 0
    assert chunks[0].page_number == 1
    assert chunks[0].token_count == 3


@pytest.mark.asyncio
async def test_chunk_document_splits_long_text_without_losing_content(
    token_counter: FakeTokenCounter,
) -> None:
    original_text = "one two three four five six"
    document = ExtractedDocument(pages=(ExtractedPage(original_text, page_number=1),))

    chunks = await chunk_document(
        document,
        token_counter,
        chunk_size=3,
        chunk_overlap=0,
    )

    assert len(chunks) >= 2
    assert "".join(chunk.content for chunk in chunks) == original_text
    assert all(chunk.token_count <= 3 for chunk in chunks)
    assert all(chunk.token_count == len(chunk.content.split()) for chunk in chunks)
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))


@pytest.mark.asyncio
async def test_chunk_document_preserves_page_numbers(
    token_counter: FakeTokenCounter,
) -> None:
    document = ExtractedDocument(
        pages=(
            ExtractedPage("one two three", page_number=1),
            ExtractedPage("four five six", page_number=2),
        )
    )

    chunks = await chunk_document(
        document,
        token_counter,
        chunk_size=2,
        chunk_overlap=0,
    )

    assert [chunk.page_number for chunk in chunks] == [1, 1, 2, 2]


@pytest.mark.asyncio
async def test_chunk_document_uses_sequential_indexes_across_pages(
    token_counter: FakeTokenCounter,
) -> None:
    document = ExtractedDocument(
        pages=(
            ExtractedPage("one two", page_number=1),
            ExtractedPage("three four", page_number=2),
        )
    )

    chunks = await chunk_document(
        document,
        token_counter,
        chunk_size=1,
        chunk_overlap=0,
    )

    assert [chunk.chunk_index for chunk in chunks] == list(range(4))


@pytest.mark.asyncio
async def test_chunk_document_skips_empty_pages(
    token_counter: FakeTokenCounter,
) -> None:
    document = ExtractedDocument(
        pages=(
            ExtractedPage("", page_number=1),
            ExtractedPage("one two", page_number=2),
        )
    )

    chunks = await chunk_document(
        document,
        token_counter,
        chunk_size=5,
        chunk_overlap=0,
    )

    assert len(chunks) == 1
    assert chunks[0].page_number == 2


@pytest.mark.asyncio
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
async def test_chunk_document_rejects_invalid_chunk_configuration(
    token_counter: FakeTokenCounter,
    chunk_size: int,
    chunk_overlap: int,
) -> None:
    document = ExtractedDocument(pages=(ExtractedPage("one two three", page_number=1),))

    with pytest.raises(ValueError):
        await chunk_document(
            document,
            token_counter,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )


@pytest.mark.asyncio
async def test_chunk_document_does_not_assume_monotonic_token_counts() -> None:
    document = ExtractedDocument(pages=(ExtractedPage("one two three", page_number=1),))

    chunks = await chunk_document(
        document,
        NonMonotonicTokenCounter(),
        chunk_size=2,
        chunk_overlap=0,
    )

    assert len(chunks) == 1
    assert chunks[0].content == "one two three"
    assert chunks[0].token_count == 2


@pytest.mark.asyncio
async def test_chunk_document_splits_oversized_word() -> None:
    document = ExtractedDocument(pages=(ExtractedPage("abcdefgh", page_number=1),))

    class CharacterTokenCounter:
        async def count_tokens(self, text: str) -> int:
            return len(text)

    chunks = await chunk_document(
        document,
        CharacterTokenCounter(),
        chunk_size=3,
        chunk_overlap=0,
    )

    assert [chunk.content for chunk in chunks] == ["abc", "def", "gh"]
    assert [chunk.token_count for chunk in chunks] == [3, 3, 2]
    assert "".join(chunk.content for chunk in chunks) == "abcdefgh"


class CountingTokenCounter:
    """Track token-counting requests and return a fixed count."""

    def __init__(self, token_count: int) -> None:
        self.token_count = token_count
        self.calls = 0

    async def count_tokens(self, text: str) -> int:
        self.calls += 1
        return self.token_count


class InvalidTokenCounter:
    """Return an invalid token count."""

    async def count_tokens(self, text: str) -> int:
        return self.token_count

    def __init__(self, token_count: object) -> None:
        self.token_count = token_count


@pytest.mark.asyncio
async def test_find_chunk_end_limits_natural_candidate_requests() -> None:
    counter = CountingTokenCounter(token_count=1)
    text = "word " * 100

    end, token_count = await _find_chunk_end(
        text=text,
        start=0,
        chunk_size=10,
        token_counter=counter,
    )

    assert end > 0
    assert token_count == 1
    assert counter.calls == 4


@pytest.mark.asyncio
async def test_find_chunk_end_fails_safely_after_bounded_character_search() -> None:
    counter = CountingTokenCounter(token_count=2)
    text = "a" * 100

    with pytest.raises(ValueError, match="bounded candidate search"):
        await _find_chunk_end(
            text=text,
            start=0,
            chunk_size=1,
            token_counter=counter,
        )

    assert counter.calls == 1 + MAX_CHARACTER_CANDIDATES


@pytest.mark.asyncio
async def test_find_overlap_start_limits_candidate_requests() -> None:
    text = "word " * 100
    counter = CountingTokenCounter(token_count=1)

    start = await _find_overlap_start(
        text=text,
        chunk_start=0,
        chunk_end=len(text),
        chunk_overlap=10,
        token_counter=counter,
    )

    assert start > 0
    assert counter.calls == 25


@pytest.mark.asyncio
async def test_chunk_document_preserves_text_with_bounded_candidates() -> None:
    original_text = " ".join(f"word{i}" for i in range(100))
    document = ExtractedDocument(pages=(ExtractedPage(original_text, page_number=1),))

    chunks = await chunk_document(
        document,
        FakeTokenCounter(),
        chunk_size=10,
        chunk_overlap=0,
    )

    assert len(chunks) > 1
    assert "".join(chunk.content for chunk in chunks) == original_text
    assert all(chunk.token_count <= 10 for chunk in chunks)


@pytest.mark.asyncio
async def test_find_overlap_start_searches_from_chunk_tail() -> None:
    text = " ".join(f"word{i}" for i in range(600))

    start = await _find_overlap_start(
        text=text,
        chunk_start=0,
        chunk_end=len(text),
        chunk_overlap=120,
        token_counter=FakeTokenCounter(),
    )

    overlap_text = text[start:]
    overlap_words = overlap_text.split()

    assert overlap_words
    assert len(overlap_words) <= 120
    assert len(overlap_words) > 100
    assert overlap_words[0] == "word483"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invalid_count",
    [-1, True, False, 1.5, "10", None],
)
async def test_count_tokens_rejects_invalid_token_counts(
    invalid_count: object,
) -> None:
    with pytest.raises(ValueError, match="invalid token count"):
        await _count_tokens(
            "sample text",
            InvalidTokenCounter(invalid_count),
        )


@pytest.mark.asyncio
async def test_count_tokens_propagates_cancellation() -> None:
    import asyncio

    class CancelledTokenCounter:
        async def count_tokens(self, text: str) -> int:
            raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await _count_tokens("sample text", CancelledTokenCounter())
