import zlib
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree
from zipfile import BadZipFile, ZipFile

from pypdf import PdfReader

from knowledge_base_rag.core.config import get_settings


class DocumentValidationError(Exception):
    """Base exception for document validation errors."""


class InvalidDocumentError(DocumentValidationError):
    """Raised when a document is invalid or corrupted."""


class UnsupportedDocumentTypeError(DocumentValidationError):
    """Raised when a document type is not supported."""


class DocumentTooLargeError(DocumentValidationError):
    """Raised when a document exceeds the configured size limit."""


def _validate_file_size(
    content: bytes,
    max_size_bytes: int | None,
) -> None:
    size_limit = (
        max_size_bytes
        if max_size_bytes is not None
        else get_settings().max_upload_size_bytes
    )

    if len(content) > size_limit:
        raise DocumentTooLargeError(
            f"File size exceeds the maximum allowed size of {size_limit} bytes."
        )


def _validate_content_type(
    content_type: str | None,
    expected_content_type: str,
) -> None:
    if content_type is None:
        return

    normalized_content_type = content_type.split(";", maxsplit=1)[0].strip().lower()

    if normalized_content_type != expected_content_type:
        raise UnsupportedDocumentTypeError("The provided MIME type is not supported.")


def validate_pdf_file(
    content: bytes,
    filename: str,
    content_type: str | None = None,
    max_size_bytes: int | None = None,
) -> None:
    """Validate a PDF file before storing it."""

    _validate_file_size(content, max_size_bytes)

    if not filename or Path(filename).suffix.lower() != ".pdf":
        raise UnsupportedDocumentTypeError("Only PDF files are supported.")

    _validate_content_type(content_type, "application/pdf")

    if not content:
        raise InvalidDocumentError("The uploaded file is empty.")

    if not content.startswith(b"%PDF-"):
        raise InvalidDocumentError("The file does not have a valid PDF signature.")

    try:
        reader = PdfReader(BytesIO(content), strict=True)

        if reader.is_encrypted:
            raise InvalidDocumentError("Encrypted PDF files are not supported.")

        len(reader.pages)

    except InvalidDocumentError:
        raise
    except Exception as exc:
        raise InvalidDocumentError(
            "The PDF file is corrupted or cannot be read."
        ) from exc


def validate_docx_file(
    content: bytes,
    filename: str,
    content_type: str | None = None,
    max_size_bytes: int | None = None,
) -> None:
    """Validate a DOCX file before storing it."""

    _validate_file_size(content, max_size_bytes)

    if not filename or Path(filename).suffix.lower() != ".docx":
        raise UnsupportedDocumentTypeError("Only DOCX files are supported.")

    _validate_content_type(
        content_type,
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )

    if not content:
        raise InvalidDocumentError("The uploaded file is empty.")

    settings = get_settings()
    max_archive_files = settings.max_docx_archive_files
    max_uncompressed_size = settings.max_docx_uncompressed_size_bytes

    required_files = {
        "[Content_Types].xml",
        "word/document.xml",
    }

    try:
        with ZipFile(BytesIO(content)) as archive:
            archive_infos = archive.infolist()

            # Limit the number of entries in the ZIP archive.
            if len(archive_infos) > max_archive_files:
                raise DocumentTooLargeError("The DOCX archive contains too many files.")

            # Reject duplicate entry names to avoid ambiguous ZIP contents.
            archive_names = [info.filename for info in archive_infos]

            if len(archive_names) != len(set(archive_names)):
                raise InvalidDocumentError(
                    "The DOCX archive contains duplicate file entries."
                )

            # Check the total uncompressed size before reading any entry.
            total_uncompressed_size = sum(info.file_size for info in archive_infos)

            if total_uncompressed_size > max_uncompressed_size:
                raise DocumentTooLargeError(
                    "The DOCX archive exceeds the maximum uncompressed size."
                )

            archive_files = set(archive_names)

            if not required_files.issubset(archive_files):
                raise InvalidDocumentError(
                    "The DOCX file is missing required components."
                )

            content_types_root = ElementTree.fromstring(
                archive.read("[Content_Types].xml")
            )
            document_root = ElementTree.fromstring(archive.read("word/document.xml"))

            content_types_namespace = (
                "{http://schemas.openxmlformats.org/package/2006/content-types}"
            )
            word_namespace = (
                "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
            )

            if content_types_root.tag != f"{content_types_namespace}Types":
                raise InvalidDocumentError(
                    "The DOCX content types XML has an invalid structure."
                )

            if document_root.tag != f"{word_namespace}document":
                raise InvalidDocumentError(
                    "The DOCX document XML has an invalid structure."
                )

            body_element = document_root.find(f"{word_namespace}body")

            if body_element is None:
                raise InvalidDocumentError(
                    "The DOCX document XML is missing the required body element."
                )
            expected_content_type = (
                "application/vnd.openxmlformats-officedocument."
                "wordprocessingml.document.main+xml"
            )

            has_document_content_type = any(
                element.attrib.get("PartName") == "/word/document.xml"
                and element.attrib.get("ContentType") == expected_content_type
                for element in content_types_root.findall(
                    f"{content_types_namespace}Override"
                )
            )

            if not has_document_content_type:
                raise InvalidDocumentError(
                    "The DOCX file has an invalid document content type."
                )

    except (InvalidDocumentError, DocumentTooLargeError):
        raise
    except (
        BadZipFile,
        KeyError,
        ElementTree.ParseError,
        OSError,
        RuntimeError,
        EOFError,
        zlib.error,
        NotImplementedError,
    ) as exc:
        raise InvalidDocumentError(
            "The DOCX file is corrupted or cannot be read."
        ) from exc


def validate_document(
    content: bytes,
    filename: str,
    content_type: str | None = None,
    max_size_bytes: int | None = None,
) -> None:
    """Validate a supported document based on its file extension."""

    extension = Path(filename).suffix.lower() if filename else ""

    validators = {
        ".pdf": validate_pdf_file,
        ".docx": validate_docx_file,
    }

    validator = validators.get(extension)

    if validator is None:
        raise UnsupportedDocumentTypeError("Only PDF and DOCX files are supported.")

    validator(
        content=content,
        filename=filename,
        content_type=content_type,
        max_size_bytes=max_size_bytes,
    )
