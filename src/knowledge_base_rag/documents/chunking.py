import re
from dataclasses import dataclass
from itertools import islice

from knowledge_base_rag.documents.extraction import ExtractedDocument
from knowledge_base_rag.embeddings.base import TokenCounter

MAX_CANDIDATE_UNITS = 32
MAX_CHARACTER_CANDIDATES = 64
WORDS_PER_CHUNK_CANDIDATE = 32
WORDS_PER_OVERLAP_CANDIDATE = 4


@dataclass(frozen=True, slots=True)
class DocumentChunk:
    content: str
    chunk_index: int
    page_number: int | None
    token_count: int


async def _count_tokens(text: str, token_counter: TokenCounter) -> int:
    """Count tokens and validate the provider response."""

    token_count = await token_counter.count_tokens(text)

    if (
        not isinstance(token_count, int)
        or isinstance(token_count, bool)
        or token_count < 0
    ):
        raise ValueError("Token counter returned an invalid token count.")

    return token_count


async def _find_chunk_end(
    text: str,
    start: int,
    chunk_size: int,
    token_counter: TokenCounter,
) -> tuple[int, int]:
    """Find a valid chunk end within a bounded number of candidates."""

    words = list(
        islice(
            re.finditer(r"\S+\s*", text[start:]),
            MAX_CANDIDATE_UNITS * WORDS_PER_CHUNK_CANDIDATE,
        )
    )

    if not words:
        raise ValueError("Unable to find a valid chunk boundary.")

    candidate_indices = [
        index
        for index in range(len(words))
        if (index + 1) % WORDS_PER_CHUNK_CANDIDATE == 0 or index == len(words) - 1
    ]

    best_end = start
    best_count = 0
    checked_ends: set[int] = set()

    for index in candidate_indices:
        end = start + words[index].end()
        candidate_count = await _count_tokens(text[start:end], token_counter)
        checked_ends.add(end)

        if candidate_count <= chunk_size:
            best_end = end
            best_count = candidate_count

    if best_end > start:
        return best_end, best_count

    first_group = words[:WORDS_PER_CHUNK_CANDIDATE]

    for match in first_group:
        end = start + match.end()

        if end in checked_ends:
            continue

        candidate_count = await _count_tokens(text[start:end], token_counter)

        if candidate_count <= chunk_size:
            best_end = end
            best_count = candidate_count

    if best_end > start:
        return best_end, best_count

    first_word_end = start + words[0].end()
    character_end = min(
        first_word_end,
        start + MAX_CHARACTER_CANDIDATES,
    )

    for end in range(start + 1, character_end + 1):
        candidate_count = await _count_tokens(text[start:end], token_counter)

        if candidate_count <= chunk_size:
            best_end = end
            best_count = candidate_count

    if best_end == start:
        raise ValueError(
            "Unable to fit a text segment within the chunk size "
            "using the bounded candidate search."
        )

    return best_end, best_count


async def _find_overlap_start(
    text: str,
    chunk_start: int,
    chunk_end: int,
    chunk_overlap: int,
    token_counter: TokenCounter,
) -> int:
    """Find an overlap start within a bounded number of word boundaries."""

    if chunk_overlap == 0:
        return chunk_end

    words = list(re.finditer(r"\S+", text[chunk_start:chunk_end]))

    candidate_words = words[-(MAX_CANDIDATE_UNITS * WORDS_PER_OVERLAP_CANDIDATE) :]

    best_start = chunk_end

    for index in range(
        WORDS_PER_OVERLAP_CANDIDATE - 1,
        len(candidate_words),
        WORDS_PER_OVERLAP_CANDIDATE,
    ):
        match = candidate_words[index]
        candidate_start = chunk_start + match.start()

        if candidate_start <= chunk_start:
            continue

        candidate_count = await _count_tokens(
            text[candidate_start:chunk_end],
            token_counter,
        )

        if candidate_count <= chunk_overlap:
            best_start = min(best_start, candidate_start)

    return best_start


async def chunk_document(
    document: ExtractedDocument,
    token_counter: TokenCounter,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> tuple[DocumentChunk, ...]:
    """Split an extracted document into overlapping, token-counted chunks."""

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "Chunk overlap must be non-negative and smaller than chunk size."
        )

    chunks: list[DocumentChunk] = []
    chunk_index = 0

    for page in document.pages:
        text = page.text

        if not text.strip():
            continue

        start = 0

        while start < len(text):
            end, token_count = await _find_chunk_end(
                text=text,
                start=start,
                chunk_size=chunk_size,
                token_counter=token_counter,
            )

            content = text[start:end]

            if content.strip():
                chunks.append(
                    DocumentChunk(
                        content=content,
                        chunk_index=chunk_index,
                        page_number=page.page_number,
                        token_count=token_count,
                    )
                )
                chunk_index += 1

            if end >= len(text):
                break

            next_start = await _find_overlap_start(
                text=text,
                chunk_start=start,
                chunk_end=end,
                chunk_overlap=chunk_overlap,
                token_counter=token_counter,
            )

            if next_start <= start or next_start >= end:
                next_start = end

            start = next_start

    return tuple(chunks)
