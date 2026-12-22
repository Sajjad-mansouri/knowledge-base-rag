import uuid

import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from knowledge_base_rag.models.document import Document


@pytest.mark.asyncio
async def test_document_persistence(
    db_session: AsyncSession,
) -> None:
    document = Document(
        filename="architecture.pdf",
        storage_path=f"documents/{uuid.uuid4()}.pdf",
        file_type="pdf",
        file_size=1024,
        checksum="a" * 64,
    )

    db_session.add(document)
    await db_session.flush()

    document_id = document.id

    result = await db_session.execute(
        select(Document).where(Document.id == document_id)
    )
    persisted_document = result.scalar_one()

    assert persisted_document.filename == "architecture.pdf"
    assert persisted_document.file_type == "pdf"
    assert persisted_document.file_size == 1024
    assert persisted_document.checksum == "a" * 64
    assert persisted_document.status == "uploaded"
    assert persisted_document.error_message is None
    assert persisted_document.created_at is not None
    assert persisted_document.updated_at is not None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("file_size", "checksum", "status"),
    [
        pytest.param(0, "a" * 64, "uploaded", id="non-positive-file-size"),
        pytest.param(1024, "a" * 63, "uploaded", id="invalid-checksum-length"),
        pytest.param(1024, "a" * 64, "invalid", id="invalid-status"),
    ],
)
async def test_invalid_document_constraints_are_rejected(
    db_session: AsyncSession,
    file_size: int,
    checksum: str,
    status: str,
) -> None:
    document = Document(
        filename="architecture.pdf",
        storage_path=f"documents/{uuid.uuid4()}.pdf",
        file_type="pdf",
        file_size=file_size,
        checksum=checksum,
        status=status,
    )

    db_session.add(document)

    with pytest.raises(IntegrityError):
        await db_session.flush()

    await db_session.rollback()
