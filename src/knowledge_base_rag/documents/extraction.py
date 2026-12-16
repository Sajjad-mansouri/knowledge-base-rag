from dataclasses import dataclass
from io import BytesIO

from docx import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader


class DocumentExtractionError(Exception):
    """Raised when a document cannot be processed."""


@dataclass(frozen=True, slots=True)
class ExtractedPage:
    text: str
    page_number: int | None = None


@dataclass(frozen=True, slots=True)
class ExtractedDocument:
    pages: tuple[ExtractedPage, ...]

    @property
    def full_text(self) -> str:
        return "\n\n".join(page.text for page in self.pages if page.text.strip())


def extract_pdf(content: bytes) -> ExtractedDocument:
    """Extract text from a PDF while preserving page boundaries."""

    try:
        reader = PdfReader(BytesIO(content), strict=True)

        if reader.is_encrypted:
            raise DocumentExtractionError("Encrypted PDF files are not supported.")

        pages = tuple(
            ExtractedPage(
                text=page.extract_text() or "",
                page_number=index + 1,
            )
            for index, page in enumerate(reader.pages)
        )

        return ExtractedDocument(pages=pages)

    except DocumentExtractionError:
        raise
    except Exception as exc:
        raise DocumentExtractionError("The PDF file could not be processed.") from exc


def extract_docx(content: bytes) -> ExtractedDocument:
    """Extract paragraphs and tables from a DOCX in document order."""

    try:
        document = DocxDocument(BytesIO(content))
        content_blocks: list[str] = []

        for child in document.element.body.iterchildren():
            if isinstance(child, CT_P):
                paragraph = Paragraph(child, document)
                text = paragraph.text.strip()

                if text:
                    content_blocks.append(text)

            elif isinstance(child, CT_Tbl):
                table = Table(child, document)

                for row in table.rows:
                    cells = [cell.text.strip() for cell in row.cells]

                    row_text = "\t".join(cells)

                    if row_text.strip():
                        content_blocks.append(row_text)

        extracted_text = "\n".join(content_blocks)

        if not extracted_text.strip():
            return ExtractedDocument(pages=())

        return ExtractedDocument(
            pages=(
                ExtractedPage(
                    text=extracted_text,
                    page_number=None,
                ),
            )
        )

    except Exception as exc:
        raise DocumentExtractionError("The DOCX file could not be processed.") from exc
