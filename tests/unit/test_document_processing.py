from collections.abc import Sequence
from unittest.mock import Mock

import pytest
from docx import Document as DocxDocument

from knowledge_base_rag.documents import extraction
from knowledge_base_rag.documents.chunking import Tokenizer
from knowledge_base_rag.documents.extraction import (
    DocumentExtractionError,
)
from knowledge_base_rag.documents.processing import process_document


class WhitespaceTokenizer:
    """Deterministic tokenizer for testing the processing pipeline."""

    def encode(self, text: str) -> list[int]:
        return list(range(len(text.split())))

    def decode(self, tokens: Sequence[int]) -> str:
        return " ".join(f"token-{token}" for token in tokens)


@pytest.fixture
def tokenizer() -> Tokenizer:
    return WhitespaceTokenizer()


def create_docx() -> bytes:
    import io

    document = DocxDocument()
    document.add_paragraph("First paragraph")
    document.add_paragraph("Second paragraph")

    buffer = io.BytesIO()
    document.save(buffer)

    return buffer.getvalue()


def test_process_document_rejects_unsupported_extension(
    tokenizer: Tokenizer,
) -> None:
    with pytest.raises(
        DocumentExtractionError,
        match="Only PDF and DOCX files are supported.",
    ):
        process_document(
            content=b"content",
            filename="sample.txt",
            tokenizer=tokenizer,
        )


def test_process_document_rejects_corrupted_pdf(
    tokenizer: Tokenizer,
) -> None:
    with pytest.raises(DocumentExtractionError):
        process_document(
            content=b"not-a-pdf",
            filename="sample.pdf",
            tokenizer=tokenizer,
        )


def test_process_document_processes_docx(
    tokenizer: Tokenizer,
) -> None:
    chunks = process_document(
        content=create_docx(),
        filename="sample.docx",
        tokenizer=tokenizer,
        chunk_size=10,
        chunk_overlap=0,
    )

    assert len(chunks) == 1
    assert chunks[0].chunk_index == 0
    assert chunks[0].page_number is None
    assert chunks[0].token_count == 4
    assert chunks[0].content == ("token-0 token-1 token-2 token-3")


def test_process_document_preserves_pdf_page_numbers(
    tokenizer: Tokenizer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_page = Mock()
    first_page.extract_text.return_value = "First page content"

    second_page = Mock()
    second_page.extract_text.return_value = "Second page content"

    reader = Mock()
    reader.is_encrypted = False
    reader.pages = [first_page, second_page]

    monkeypatch.setattr(
        extraction,
        "PdfReader",
        lambda *args, **kwargs: reader,
    )

    chunks = process_document(
        content=b"mock-pdf",
        filename="sample.pdf",
        tokenizer=tokenizer,
        chunk_size=10,
        chunk_overlap=0,
    )

    assert len(chunks) == 2
    assert [chunk.page_number for chunk in chunks] == [1, 2]
    assert [chunk.chunk_index for chunk in chunks] == [0, 1]
    assert chunks[0].content == "token-0 token-1 token-2"
    assert chunks[1].content == "token-0 token-1 token-2"


def test_process_document_handles_empty_docx(
    tokenizer: Tokenizer,
) -> None:
    from io import BytesIO

    document = DocxDocument()
    buffer = BytesIO()
    document.save(buffer)

    chunks = process_document(
        content=buffer.getvalue(),
        filename="empty.docx",
        tokenizer=tokenizer,
    )

    assert chunks == ()
