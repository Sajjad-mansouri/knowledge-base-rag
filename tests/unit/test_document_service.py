import asyncio
import hashlib
from io import BytesIO
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from pypdf import PdfWriter
from sqlalchemy.ext.asyncio import AsyncSession

from knowledge_base_rag.documents.service import DocumentService
from knowledge_base_rag.documents.validator import InvalidDocumentError
from knowledge_base_rag.models.document import Document
from knowledge_base_rag.storage.local import LocalStorage


def create_pdf() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)

    buffer = BytesIO()
    writer.write(buffer)

    return buffer.getvalue()


@pytest.fixture
def storage(tmp_path: Path) -> LocalStorage:
    return LocalStorage(root=tmp_path / "storage")


@pytest.fixture
def session() -> AsyncMock:
    return AsyncMock(spec=AsyncSession)


@pytest.fixture
def service(
    session: AsyncMock,
    storage: LocalStorage,
) -> DocumentService:
    return DocumentService(session=session, storage=storage)


@pytest.mark.asyncio
async def test_upload_document_saves_file_and_creates_record(
    service: DocumentService,
    session: AsyncMock,
    storage: LocalStorage,
) -> None:
    content = create_pdf()
    document = await service.upload_document(
        content=content,
        filename="report.pdf",
        content_type="application/pdf",
    )

    assert isinstance(document, Document)
    assert document.filename == "report.pdf"
    assert document.file_type == "pdf"
    assert document.file_size == len(content)
    assert document.checksum == hashlib.sha256(content).hexdigest()
    assert document.status == "uploaded"

    stored_path = Path(document.storage_path)

    assert stored_path.parent == storage.root
    assert stored_path.is_file()
    assert stored_path.read_bytes() == content

    session.add.assert_called_once_with(document)
    session.commit.assert_awaited_once()
    session.refresh.assert_awaited_once_with(document)


@pytest.mark.asyncio
async def test_upload_document_rejects_invalid_file(
    service: DocumentService,
    session: AsyncMock,
    storage: LocalStorage,
) -> None:
    with pytest.raises(InvalidDocumentError):
        await service.upload_document(
            content=b"invalid content",
            filename="report.pdf",
            content_type="application/pdf",
        )

    session.add.assert_not_called()
    session.commit.assert_not_awaited()
    assert not storage.root.exists()


@pytest.mark.asyncio
async def test_upload_document_rolls_back_and_deletes_file_on_commit_failure(
    service: DocumentService,
    session: AsyncMock,
    storage: LocalStorage,
) -> None:
    content = create_pdf()
    session.commit.side_effect = RuntimeError("Database error")

    with pytest.raises(RuntimeError, match="Database error"):
        await service.upload_document(
            content=content,
            filename="report.pdf",
            content_type="application/pdf",
        )

    session.add.assert_called_once()
    session.rollback.assert_awaited_once()
    session.refresh.assert_not_awaited()

    files = list(storage.root.glob("*"))

    assert files == []


@pytest.mark.asyncio
async def test_upload_document_preserves_commit_error_when_file_cleanup_fails(
    service: DocumentService,
    session: AsyncMock,
    storage: LocalStorage,
) -> None:
    content = create_pdf()

    session.commit.side_effect = RuntimeError("Database error")

    storage.delete = AsyncMock(
        side_effect=OSError("Storage cleanup failed"),
    )

    with pytest.raises(RuntimeError, match="Database error"):
        await service.upload_document(
            content=content,
            filename="report.pdf",
            content_type="application/pdf",
        )

    session.rollback.assert_awaited_once()
    storage.delete.assert_awaited_once()


@pytest.mark.asyncio
async def test_upload_document_does_not_create_record_when_storage_save_fails(
    service: DocumentService,
    session: AsyncMock,
    storage: LocalStorage,
) -> None:
    content = create_pdf()

    storage.save = AsyncMock(
        side_effect=OSError("Storage write failed"),
    )

    with pytest.raises(OSError, match="Storage write failed"):
        await service.upload_document(
            content=content,
            filename="report.pdf",
            content_type="application/pdf",
        )

    session.add.assert_not_called()
    session.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_upload_document_cleans_up_when_commit_is_cancelled(
    service: DocumentService,
    session: AsyncMock,
    storage: LocalStorage,
) -> None:
    content = create_pdf()
    session.commit.side_effect = asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await service.upload_document(
            content=content,
            filename="report.pdf",
            content_type="application/pdf",
        )

    session.add.assert_called_once()
    session.rollback.assert_awaited_once()
    session.refresh.assert_not_awaited()

    assert list(storage.root.iterdir()) == []


@pytest.mark.asyncio
async def test_upload_document_deletes_file_when_rollback_is_cancelled(
    service: DocumentService,
    session: AsyncMock,
    storage: LocalStorage,
) -> None:
    content = create_pdf()

    session.commit.side_effect = asyncio.CancelledError
    session.rollback.side_effect = asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await service.upload_document(
            content=content,
            filename="report.pdf",
            content_type="application/pdf",
        )

    session.rollback.assert_awaited_once()
    session.refresh.assert_not_awaited()

    assert list(storage.root.iterdir()) == []


@pytest.mark.asyncio
async def test_upload_document_deletes_file_when_rollback_fails(
    service: DocumentService,
    session: AsyncMock,
    storage: LocalStorage,
) -> None:
    content = create_pdf()

    session.commit.side_effect = RuntimeError("Database error")
    session.rollback.side_effect = RuntimeError("Rollback failed")

    with pytest.raises(RuntimeError, match="Database error"):
        await service.upload_document(
            content=content,
            filename="report.pdf",
            content_type="application/pdf",
        )

    session.rollback.assert_awaited_once()
    session.refresh.assert_not_awaited()
    assert list(storage.root.iterdir()) == []


@pytest.mark.asyncio
async def test_upload_document_preserves_cancellation_when_file_cleanup_fails(
    service: DocumentService,
    session: AsyncMock,
    storage: LocalStorage,
) -> None:
    content = create_pdf()

    session.commit.side_effect = asyncio.CancelledError
    storage.delete = AsyncMock(
        side_effect=OSError("Storage cleanup failed"),
    )

    with pytest.raises(asyncio.CancelledError):
        await service.upload_document(
            content=content,
            filename="report.pdf",
            content_type="application/pdf",
        )

    session.rollback.assert_awaited_once()
    storage.delete.assert_awaited_once()
