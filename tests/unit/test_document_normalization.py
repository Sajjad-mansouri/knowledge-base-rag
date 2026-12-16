import pytest

from knowledge_base_rag.documents.extraction import (
    ExtractedDocument,
    ExtractedPage,
)
from knowledge_base_rag.documents.normalization import (
    normalize_document,
    normalize_text,
)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("  Hello World  ", "Hello World"),
        ("Hello\r\nWorld", "Hello\nWorld"),
        ("Hello\rWorld", "Hello\nWorld"),
        ("Hello\u00a0World", "Hello World"),
        ("Hello\n\n\n\nWorld", "Hello\n\nWorld"),
        ("  First line  \n  Second line  ", "First line\nSecond line"),
        ("", ""),
        ("   \n   ", ""),
    ],
)
def test_normalize_text(source: str, expected: str) -> None:
    assert normalize_text(source) == expected


def test_normalize_text_preserves_tabs() -> None:
    assert normalize_text("Name\tAge") == "Name\tAge"


def test_normalize_text_preserves_persian_content() -> None:
    source = "  سلام\u00a0دنیا  "

    assert normalize_text(source) == "سلام دنیا"


def test_normalize_text_applies_unicode_nfc() -> None:
    source = "e\u0301"

    assert normalize_text(source) == "é"


def test_normalize_document_preserves_page_numbers() -> None:
    document = ExtractedDocument(
        pages=(
            ExtractedPage("  First page  ", page_number=1),
            ExtractedPage("  Second page  ", page_number=2),
        )
    )

    result = normalize_document(document)

    assert result.pages[0].text == "First page"
    assert result.pages[1].text == "Second page"
    assert result.pages[0].page_number == 1
    assert result.pages[1].page_number == 2


def test_normalize_document_preserves_missing_page_number() -> None:
    document = ExtractedDocument(pages=(ExtractedPage("  DOCX content  "),))

    result = normalize_document(document)

    assert result.pages[0].text == "DOCX content"
    assert result.pages[0].page_number is None


def test_normalize_document_preserves_empty_pages() -> None:
    document = ExtractedDocument(
        pages=(
            ExtractedPage("", page_number=1),
            ExtractedPage("  Content  ", page_number=2),
        )
    )

    result = normalize_document(document)

    assert len(result.pages) == 2
    assert result.pages[0].text == ""
    assert result.pages[0].page_number == 1
    assert result.pages[1].text == "Content"
    assert result.pages[1].page_number == 2


def test_normalize_document_preserves_empty_document() -> None:
    document = ExtractedDocument(pages=())

    result = normalize_document(document)

    assert result.pages == ()
    assert result.full_text == ""
