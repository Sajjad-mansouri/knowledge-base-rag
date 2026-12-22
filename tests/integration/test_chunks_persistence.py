import uuid

import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from knowledge_base_rag.models.chunk import Chunk
from knowledge_base_rag.models.document import Document


@pytest.mark.asyncio
async def test_chunk_persistence(
    db_session: AsyncSession,
) -> None:
    document = Document(
        filename="architecture.pdf",
        storage_path=f"documents/{uuid.uuid4()}.pdf",
        file_type="pdf",
        file_size=1024,
        checksum="b" * 64,
    )
    db_session.add(document)
    await db_session.flush()

    chunk = Chunk(
        document_id=document.id,
        content="This is a test document chunk.",
        chunk_index=0,
        page_number=1,
        token_count=8,
        embedding=[0.1] * 1536,
        metadata_={"source": "integration_test"},
    )
    db_session.add(chunk)
    await db_session.flush()

    result = await db_session.execute(
        select(Chunk).where(Chunk.document_id == document.id)
    )
    persisted_chunk = result.scalar_one()

    assert persisted_chunk.document_id == document.id
    assert persisted_chunk.content == "This is a test document chunk."
    assert persisted_chunk.chunk_index == 0
    assert persisted_chunk.page_number == 1
    assert persisted_chunk.token_count == 8
    assert len(persisted_chunk.embedding) == 1536
    assert persisted_chunk.metadata_ == {"source": "integration_test"}
    assert persisted_chunk.created_at is not None


@pytest.mark.asyncio
async def test_deleting_document_cascades_to_chunks(
    db_session: AsyncSession,
) -> None:
    document = Document(
        filename="architecture.pdf",
        storage_path=f"documents/{uuid.uuid4()}.pdf",
        file_type="pdf",
        file_size=1024,
        checksum="c" * 64,
    )
    db_session.add(document)
    await db_session.flush()

    chunk = Chunk(
        document_id=document.id,
        content="This chunk should be deleted with its document.",
        chunk_index=0,
        page_number=1,
        token_count=10,
        embedding=[0.1] * 1536,
    )
    db_session.add(chunk)
    await db_session.flush()

    document_id = document.id
    chunk_id = chunk.id

    await db_session.delete(document)
    await db_session.flush()

    result = await db_session.execute(select(Chunk).where(Chunk.id == chunk_id))

    assert result.scalar_one_or_none() is None

    result = await db_session.execute(
        select(Document).where(Document.id == document_id)
    )

    assert result.scalar_one_or_none() is None


@pytest.mark.asyncio
async def test_negative_chunk_index_is_rejected(
    db_session: AsyncSession,
) -> None:
    document = Document(
        filename="architecture.pdf",
        storage_path=f"documents/{uuid.uuid4()}.pdf",
        file_type="pdf",
        file_size=1024,
        checksum="d" * 64,
    )
    db_session.add(document)
    await db_session.flush()

    chunk = Chunk(
        document_id=document.id,
        content="Invalid chunk index.",
        chunk_index=-1,
        page_number=1,
        token_count=5,
        embedding=[0.1] * 1536,
    )
    db_session.add(chunk)

    with pytest.raises(IntegrityError):
        await db_session.flush()

    await db_session.rollback()


@pytest.mark.asyncio
async def test_negative_token_count_is_rejected(
    db_session: AsyncSession,
) -> None:
    document = Document(
        filename="architecture.pdf",
        storage_path=f"documents/{uuid.uuid4()}.pdf",
        file_type="pdf",
        file_size=1024,
        checksum="e" * 64,
    )
    db_session.add(document)
    await db_session.flush()

    chunk = Chunk(
        document_id=document.id,
        content="Invalid token count.",
        chunk_index=0,
        page_number=1,
        token_count=-1,
        embedding=[0.1] * 1536,
    )
    db_session.add(chunk)

    with pytest.raises(IntegrityError):
        await db_session.flush()

    await db_session.rollback()


@pytest.mark.asyncio
async def test_zero_page_number_is_rejected(
    db_session: AsyncSession,
) -> None:
    document = Document(
        filename="architecture.pdf",
        storage_path=f"documents/{uuid.uuid4()}.pdf",
        file_type="pdf",
        file_size=1024,
        checksum="f" * 64,
    )
    db_session.add(document)
    await db_session.flush()

    chunk = Chunk(
        document_id=document.id,
        content="Invalid page number.",
        chunk_index=0,
        page_number=0,
        token_count=5,
        embedding=[0.1] * 1536,
    )
    db_session.add(chunk)

    with pytest.raises(IntegrityError):
        await db_session.flush()

    await db_session.rollback()


@pytest.mark.asyncio
async def test_duplicate_chunk_index_for_document_is_rejected(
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

    first_chunk = Chunk(
        document_id=document.id,
        content="First chunk.",
        chunk_index=0,
        page_number=1,
        token_count=5,
        embedding=[0.1] * 1536,
    )
    db_session.add(first_chunk)
    await db_session.flush()

    duplicate_chunk = Chunk(
        document_id=document.id,
        content="Duplicate chunk index.",
        chunk_index=0,
        page_number=1,
        token_count=6,
        embedding=[0.2] * 1536,
    )
    db_session.add(duplicate_chunk)

    with pytest.raises(IntegrityError):
        await db_session.flush()

    await db_session.rollback()


@pytest.mark.asyncio
async def test_chunk_with_nonexistent_document_is_rejected(
    db_session: AsyncSession,
) -> None:
    chunk = Chunk(
        document_id=uuid.uuid4(),
        content="Chunk referencing a nonexistent document.",
        chunk_index=0,
        page_number=1,
        token_count=7,
        embedding=[0.1] * 1536,
    )
    db_session.add(chunk)

    with pytest.raises(IntegrityError):
        await db_session.flush()

    await db_session.rollback()
