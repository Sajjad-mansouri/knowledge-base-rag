import asyncio
from io import BytesIO
from unittest.mock import Mock

import pytest
from docx import Document as DocxDocument
from pypdf import PdfWriter

from knowledge_base_rag.documents import extraction
from knowledge_base_rag.documents.extraction import (
    DocumentExtractionError,
    extract_docx,
    extract_pdf,
)


def create_blank_pdf(page_count: int = 2) -> bytes:
    writer = PdfWriter()

    for _ in range(page_count):
        writer.add_blank_page(width=612, height=792)

    buffer = BytesIO()
    writer.write(buffer)

    return buffer.getvalue()


def test_extract_pdf_preserves_page_numbers() -> None:
    result = extract_pdf(create_blank_pdf(2))

    assert len(result.pages) == 2
    assert result.pages[0].page_number == 1
    assert result.pages[1].page_number == 2


def test_extract_pdf_preserves_empty_pages() -> None:
    result = extract_pdf(create_blank_pdf(2))

    assert len(result.pages) == 2
    assert all(page.text == "" for page in result.pages)
    assert result.full_text == ""


def test_extract_pdf_returns_extracted_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_page = Mock()
    first_page.extract_text.return_value = "First page"

    second_page = Mock()
    second_page.extract_text.return_value = "Second page"

    reader = Mock()
    reader.is_encrypted = False
    reader.pages = [first_page, second_page]

    monkeypatch.setattr(extraction, "PdfReader", lambda *args, **kwargs: reader)

    result = extract_pdf(b"pdf-content")

    assert result.full_text == "First page\n\nSecond page"
    assert result.pages[0].text == "First page"
    assert result.pages[1].text == "Second page"


def test_extract_pdf_propagates_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page = Mock()
    page.extract_text.side_effect = asyncio.CancelledError

    reader = Mock()
    reader.is_encrypted = False
    reader.pages = [page]

    monkeypatch.setattr(extraction, "PdfReader", lambda *args, **kwargs: reader)

    with pytest.raises(asyncio.CancelledError):
        extract_pdf(b"pdf-content")


def test_extract_pdf_rejects_encrypted_pdf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reader = Mock()
    reader.is_encrypted = True

    monkeypatch.setattr(extraction, "PdfReader", lambda *args, **kwargs: reader)

    with pytest.raises(
        DocumentExtractionError,
        match="Encrypted PDF files are not supported.",
    ):
        extract_pdf(b"pdf-content")


def test_extract_pdf_rejects_corrupted_pdf() -> None:
    with pytest.raises(
        DocumentExtractionError,
        match="The PDF file could not be processed.",
    ):
        extract_pdf(b"not-a-pdf")


def create_docx() -> bytes:
    document = DocxDocument()

    document.add_paragraph("First paragraph")

    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Name"
    table.cell(0, 1).text = "Age"
    table.cell(1, 0).text = "Alice"
    table.cell(1, 1).text = "30"

    document.add_paragraph("Last paragraph")

    buffer = BytesIO()
    document.save(buffer)

    return buffer.getvalue()


def test_extract_docx_preserves_document_order() -> None:
    result = extract_docx(create_docx())

    assert len(result.pages) == 1
    assert result.pages[0].page_number is None

    assert result.full_text == ("First paragraph\nName\tAge\nAlice\t30\nLast paragraph")


def test_extract_docx_extracts_table_content() -> None:
    result = extract_docx(create_docx())

    assert "Name\tAge" in result.full_text
    assert "Alice\t30" in result.full_text


def test_extract_docx_returns_empty_document_without_text() -> None:
    document = DocxDocument()
    buffer = BytesIO()
    document.save(buffer)

    result = extract_docx(buffer.getvalue())

    assert result.pages == ()
    assert result.full_text == ""


def test_extract_docx_propagates_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = Mock()
    document.element.body.iterchildren.side_effect = asyncio.CancelledError

    monkeypatch.setattr(extraction, "DocxDocument", lambda *args: document)

    with pytest.raises(asyncio.CancelledError):
        extract_docx(b"docx-content")


def test_extract_docx_rejects_corrupted_document() -> None:
    with pytest.raises(
        DocumentExtractionError,
        match="The DOCX file could not be processed.",
    ):
        extract_docx(b"not-a-docx")
