from io import BytesIO
from unittest.mock import Mock

import pytest
from docx import Document as DocxDocument

from knowledge_base_rag.documents import extraction
from knowledge_base_rag.documents.extraction import (
    DocumentExtractionError,
)
from knowledge_base_rag.documents.processing import process_document


class FakeTokenCounter:
    """Deterministic asynchronous token counter for testing."""

    async def count_tokens(self, text: str) -> int:
        return len(text.split())


@pytest.fixture
def token_counter() -> FakeTokenCounter:
    return FakeTokenCounter()


def create_docx() -> bytes:
    document = DocxDocument()
    document.add_paragraph("First paragraph")
    document.add_paragraph("Second paragraph")

    buffer = BytesIO()
    document.save(buffer)

    return buffer.getvalue()


@pytest.mark.asyncio
async def test_process_document_rejects_unsupported_extension(
    token_counter: FakeTokenCounter,
) -> None:
    with pytest.raises(
        DocumentExtractionError,
        match="Only PDF and DOCX files are supported.",
    ):
        await process_document(
            content=b"content",
            filename="sample.txt",
            token_counter=token_counter,
        )


@pytest.mark.asyncio
async def test_process_document_rejects_corrupted_pdf(
    token_counter: FakeTokenCounter,
) -> None:
    with pytest.raises(DocumentExtractionError):
        await process_document(
            content=b"not-a-pdf",
            filename="sample.pdf",
            token_counter=token_counter,
        )


@pytest.mark.asyncio
async def test_process_document_processes_docx(
    token_counter: FakeTokenCounter,
) -> None:
    chunks = await process_document(
        content=create_docx(),
        filename="sample.docx",
        token_counter=token_counter,
        chunk_size=10,
        chunk_overlap=0,
    )

    assert len(chunks) == 1
    assert chunks[0].chunk_index == 0
    assert chunks[0].page_number is None
    assert chunks[0].token_count == 4
    assert "First paragraph" in chunks[0].content
    assert "Second paragraph" in chunks[0].content


@pytest.mark.asyncio
async def test_process_document_preserves_pdf_page_numbers(
    token_counter: FakeTokenCounter,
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

    chunks = await process_document(
        content=b"mock-pdf",
        filename="sample.pdf",
        token_counter=token_counter,
        chunk_size=10,
        chunk_overlap=0,
    )

    assert len(chunks) == 2
    assert [chunk.page_number for chunk in chunks] == [1, 2]
    assert [chunk.chunk_index for chunk in chunks] == [0, 1]
    assert chunks[0].content == "First page content"
    assert chunks[1].content == "Second page content"


@pytest.mark.asyncio
async def test_process_document_handles_empty_docx(
    token_counter: FakeTokenCounter,
) -> None:
    document = DocxDocument()
    buffer = BytesIO()
    document.save(buffer)

    chunks = await process_document(
        content=buffer.getvalue(),
        filename="empty.docx",
        token_counter=token_counter,
    )

    assert chunks == ()
