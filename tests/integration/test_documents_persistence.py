import uuid

import pytest
from sqlalchemy import select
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
