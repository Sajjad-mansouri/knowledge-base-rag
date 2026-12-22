import zlib
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

import pytest
from pypdf import PdfWriter

from knowledge_base_rag.documents.validator import (
    DocumentTooLargeError,
    InvalidDocumentError,
    UnsupportedDocumentTypeError,
    validate_document,
    validate_docx_file,
    validate_pdf_file,
)


def create_pdf(encrypted: bool = False) -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)

    if encrypted:
        writer.encrypt("test-password")

    buffer = BytesIO()
    writer.write(buffer)

    return buffer.getvalue()


def create_docx(
    content_types_xml: str | None = None,
    document_xml: str | None = None,
) -> bytes:
    if content_types_xml is None:
        content_types_xml = """\
<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
    <Override
        PartName="/word/document.xml"
        ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"
    />
</Types>
"""

    if document_xml is None:
        document_xml = """\
<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
    <w:body>
        <w:p>
            <w:r>
                <w:t>Hello World</w:t>
            </w:r>
        </w:p>
    </w:body>
</w:document>
"""

    buffer = BytesIO()

    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", content_types_xml)
        archive.writestr("word/document.xml", document_xml)

    return buffer.getvalue()


# PDF tests


def test_validate_valid_pdf() -> None:
    content = create_pdf()

    result = validate_pdf_file(
        content=content,
        filename="document.pdf",
        content_type="application/pdf",
    )

    assert result is None


def test_validate_pdf_without_content_type() -> None:
    validate_pdf_file(
        content=create_pdf(),
        filename="document.pdf",
        content_type=None,
    )


@pytest.mark.parametrize("filename", ["document.txt", "document.docx", "document"])
def test_validate_rejects_unsupported_pdf_extension(filename: str) -> None:
    with pytest.raises(UnsupportedDocumentTypeError):
        validate_pdf_file(
            content=create_pdf(),
            filename=filename,
        )


def test_validate_rejects_unsupported_pdf_mime_type() -> None:
    with pytest.raises(UnsupportedDocumentTypeError):
        validate_pdf_file(
            content=create_pdf(),
            filename="document.pdf",
            content_type="application/octet-stream",
        )


def test_validate_rejects_empty_pdf() -> None:
    with pytest.raises(InvalidDocumentError, match="empty"):
        validate_pdf_file(
            content=b"",
            filename="document.pdf",
        )


def test_validate_rejects_invalid_pdf_signature() -> None:
    with pytest.raises(InvalidDocumentError, match="signature"):
        validate_pdf_file(
            content=b"NOT A PDF FILE",
            filename="document.pdf",
        )


def test_validate_rejects_corrupted_pdf() -> None:
    with pytest.raises(InvalidDocumentError, match="corrupted"):
        validate_pdf_file(
            content=b"%PDF-1.7\ninvalid pdf content",
            filename="document.pdf",
        )


def test_validate_rejects_encrypted_pdf() -> None:
    with pytest.raises(InvalidDocumentError, match="Encrypted"):
        validate_pdf_file(
            content=create_pdf(encrypted=True),
            filename="document.pdf",
        )


def test_validate_rejects_pdf_exceeding_size_limit() -> None:
    with pytest.raises(DocumentTooLargeError):
        validate_pdf_file(
            content=create_pdf(),
            filename="document.pdf",
            max_size_bytes=10,
        )


# DOCX tests


def test_validate_valid_docx() -> None:
    result = validate_docx_file(
        content=create_docx(),
        filename="document.docx",
        content_type=(
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        ),
    )

    assert result is None


def test_validate_docx_without_content_type() -> None:
    validate_docx_file(
        content=create_docx(),
        filename="document.docx",
        content_type=None,
    )


@pytest.mark.parametrize(
    "filename",
    ["document.txt", "document.pdf", "document"],
)
def test_validate_rejects_unsupported_docx_extension(filename: str) -> None:
    with pytest.raises(UnsupportedDocumentTypeError):
        validate_docx_file(
            content=create_docx(),
            filename=filename,
        )


def test_validate_rejects_unsupported_docx_mime_type() -> None:
    with pytest.raises(UnsupportedDocumentTypeError):
        validate_docx_file(
            content=create_docx(),
            filename="document.docx",
            content_type="application/zip",
        )


def test_validate_rejects_empty_docx() -> None:
    with pytest.raises(InvalidDocumentError, match="empty"):
        validate_docx_file(
            content=b"",
            filename="document.docx",
        )


def test_validate_rejects_non_zip_docx() -> None:
    with pytest.raises(InvalidDocumentError, match="corrupted"):
        validate_docx_file(
            content=b"Not a DOCX file",
            filename="document.docx",
        )


def test_validate_rejects_docx_missing_required_components() -> None:
    buffer = BytesIO()

    with ZipFile(buffer, "w") as archive:
        archive.writestr("word/document.xml", "<document />")

    with pytest.raises(InvalidDocumentError, match="missing required"):
        validate_docx_file(
            content=buffer.getvalue(),
            filename="document.docx",
        )


def test_validate_rejects_invalid_docx_xml() -> None:
    content = create_docx(document_xml="<w:document>")

    with pytest.raises(InvalidDocumentError, match="corrupted"):
        validate_docx_file(
            content=content,
            filename="document.docx",
        )


def test_validate_rejects_invalid_docx_document_structure() -> None:
    content = create_docx(document_xml="<document />")

    with pytest.raises(InvalidDocumentError, match="invalid structure"):
        validate_docx_file(
            content=content,
            filename="document.docx",
        )


def test_validate_rejects_docx_without_body_element() -> None:
    document_xml = """\
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
</w:document>
"""

    with pytest.raises(InvalidDocumentError, match="body"):
        validate_docx_file(
            content=create_docx(document_xml=document_xml),
            filename="document.docx",
        )


def test_validate_rejects_invalid_docx_content_type() -> None:
    content_types_xml = """\
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
    <Override
        PartName="/word/document.xml"
        ContentType="application/xml"
    />
</Types>
"""

    with pytest.raises(InvalidDocumentError, match="content type"):
        validate_docx_file(
            content=create_docx(content_types_xml=content_types_xml),
            filename="document.docx",
        )


def test_validate_rejects_docx_exceeding_size_limit() -> None:
    with pytest.raises(DocumentTooLargeError):
        validate_docx_file(
            content=create_docx(),
            filename="document.docx",
            max_size_bytes=10,
        )


@pytest.mark.parametrize(
    ("content", "filename", "content_type"),
    [
        (create_pdf(), "document.pdf", "application/pdf"),
        (
            create_docx(),
            "document.docx",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ),
    ],
)
def test_validate_document_dispatches_by_extension(
    content: bytes,
    filename: str,
    content_type: str,
) -> None:
    result = validate_document(
        content=content,
        filename=filename,
        content_type=content_type,
    )

    assert result is None


@pytest.mark.parametrize(
    "filename",
    ["document.txt", "document", "document.xlsx"],
)
def test_validate_document_rejects_unsupported_extensions(
    filename: str,
) -> None:
    with pytest.raises(
        UnsupportedDocumentTypeError,
        match="Only PDF and DOCX",
    ):
        validate_document(
            content=b"some content",
            filename=filename,
        )


def test_validate_docx_rejects_too_many_archive_files(monkeypatch) -> None:
    from knowledge_base_rag.documents import validator

    monkeypatch.setattr(
        validator,
        "get_settings",
        lambda: SimpleNamespace(
            max_upload_size_bytes=20 * 1024 * 1024,
            max_docx_archive_files=1,
            max_docx_uncompressed_size_bytes=100 * 1024 * 1024,
        ),
    )

    content = create_docx()

    with pytest.raises(DocumentTooLargeError, match="too many files"):
        validate_docx_file(
            content=content,
            filename="document.docx",
        )


def test_validate_docx_rejects_excessive_uncompressed_size(monkeypatch) -> None:
    from knowledge_base_rag.documents import validator

    monkeypatch.setattr(
        validator,
        "get_settings",
        lambda: SimpleNamespace(
            max_upload_size_bytes=20 * 1024 * 1024,
            max_docx_archive_files=1000,
            max_docx_uncompressed_size_bytes=100,
        ),
    )

    content = create_docx()

    with pytest.raises(
        DocumentTooLargeError,
        match="uncompressed size",
    ):
        validate_docx_file(
            content=content,
            filename="document.docx",
        )


def test_validate_docx_rejects_duplicate_archive_entries() -> None:
    buffer = BytesIO()

    with ZipFile(buffer, "w") as archive:
        archive.writestr("[Content_Types].xml", "<Types />")
        archive.writestr("word/document.xml", "<document />")
        archive.writestr("word/document.xml", "<document />")

    with pytest.raises(InvalidDocumentError, match="duplicate"):
        validate_docx_file(
            content=buffer.getvalue(),
            filename="document.docx",
        )


def test_validate_docx_wraps_decompression_error() -> None:
    content = create_docx()

    with (
        patch("knowledge_base_rag.documents.validator.ZipFile.read") as mock_read,
        pytest.raises(InvalidDocumentError, match="corrupted or cannot be read"),
    ):
        mock_read.side_effect = zlib.error("Invalid compressed data")

        validate_docx_file(
            content=content,
            filename="document.docx",
        )
