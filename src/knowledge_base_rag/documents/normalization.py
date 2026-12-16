import unicodedata

from knowledge_base_rag.documents.extraction import (
    ExtractedDocument,
    ExtractedPage,
)


def normalize_text(text: str) -> str:
    """Normalize extracted text without changing its semantic content."""

    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ")

    lines = [line.strip() for line in text.split("\n")]

    normalized_lines: list[str] = []
    previous_line_was_empty = False

    for line in lines:
        is_empty = not line

        if is_empty and previous_line_was_empty:
            continue

        normalized_lines.append(line)
        previous_line_was_empty = is_empty

    return "\n".join(normalized_lines).strip()


def normalize_document(document: ExtractedDocument) -> ExtractedDocument:
    """Normalize each extracted page while preserving its metadata."""

    return ExtractedDocument(
        pages=tuple(
            ExtractedPage(
                text=normalize_text(page.text),
                page_number=page.page_number,
            )
            for page in document.pages
        )
    )
