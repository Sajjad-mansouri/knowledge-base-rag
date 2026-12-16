from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from knowledge_base_rag.documents.extraction import ExtractedDocument


class Tokenizer(Protocol):
    """Interface for encoding and decoding text tokens."""

    def encode(self, text: str) -> list[int]:
        """Convert text into token IDs."""
        ...

    def decode(self, tokens: Sequence[int]) -> str:
        """Convert token IDs back into text."""
        ...


@dataclass(frozen=True, slots=True)
class DocumentChunk:
    content: str
    chunk_index: int
    page_number: int | None
    token_count: int


def chunk_document(
    document: ExtractedDocument,
    tokenizer: Tokenizer,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> tuple[DocumentChunk, ...]:
    """Split an extracted document into overlapping token-based chunks."""

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "Chunk overlap must be non-negative and smaller than chunk size."
        )

    chunks: list[DocumentChunk] = []
    chunk_index = 0
    step_size = chunk_size - chunk_overlap

    for page in document.pages:
        if not page.text.strip():
            continue

        tokens = tokenizer.encode(page.text)

        if not tokens:
            continue

        for start in range(0, len(tokens), step_size):
            token_window = tokens[start : start + chunk_size]

            if not token_window:
                break

            content = tokenizer.decode(token_window)

            if content.strip():
                chunks.append(
                    DocumentChunk(
                        content=content,
                        chunk_index=chunk_index,
                        page_number=page.page_number,
                        token_count=len(token_window),
                    )
                )
                chunk_index += 1

            if start + chunk_size >= len(tokens):
                break

    return tuple(chunks)
