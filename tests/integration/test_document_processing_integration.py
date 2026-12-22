import hashlib
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import pytest
from docx import Document as DocxDocument
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from knowledge_base_rag.documents.chunking import DocumentChunk
from knowledge_base_rag.documents.processing_service import (
    DocumentProcessingError,
    DocumentProcessingService,
)
from knowledge_base_rag.embeddings.base import TokenCounter
from knowledge_base_rag.models.chunk import Chunk
from knowledge_base_rag.models.document import Document


class FakeStorage:
    def __init__(self, content: bytes) -> None:
        self.content = content
        self.read_paths: list[Path] = []

    async def read(self, path: Path) -> bytes:
        self.read_paths.append(path)
        return self.content


class FailingStorage:
    async def read(self, path: Path) -> bytes:
        raise OSError("Storage read failed.")


class FakeEmbeddingProvider:
    async def count_tokens(self, text: str) -> int:
        return len(text.split())

    async def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        return [[0.1] * 1536 for _ in texts]

    async def embed_query(self, text: str) -> list[float]:
        return [0.1] * 1536


def create_docx(content: str) -> bytes:
    document = DocxDocument()
    document.add_paragraph(content)

    buffer = BytesIO()
    document.save(buffer)

    return buffer.getvalue()


@pytest.mark.asyncio
async def test_document_processing_persists_embeddings(
    db_session: AsyncSession,
) -> None:
    document_content = (
        "Retrieval augmented generation connects documents "
        "to language models using semantic search."
    )
    file_content = create_docx(document_content)

    storage_path = Path(f"documents/{uuid4()}.docx")

    document = Document(
        filename="architecture.docx",
        storage_path=str(storage_path),
        file_type="docx",
        file_size=len(file_content),
        checksum=hashlib.sha256(file_content).hexdigest(),
    )
    db_session.add(document)
    await db_session.flush()

    storage = FakeStorage(file_content)
    embedding_provider = FakeEmbeddingProvider()

    service = DocumentProcessingService(
        session=db_session,
        storage=storage,
        embedding_provider=embedding_provider,
    )

    processed_document = await service.process_document(document.id)

    assert processed_document.status == "ready"
    assert processed_document.error_message is None
    assert storage.read_paths == [storage_path]

    result = await db_session.execute(
        select(Chunk)
        .where(Chunk.document_id == document.id)
        .order_by(Chunk.chunk_index)
    )
    persisted_chunks = result.scalars().all()

    assert len(persisted_chunks) == 1

    persisted_chunk = persisted_chunks[0]

    assert persisted_chunk.document_id == document.id
    assert persisted_chunk.content == document_content
    assert persisted_chunk.chunk_index == 0
    assert persisted_chunk.page_number is None
    assert persisted_chunk.token_count == len(document_content.split())

    assert len(persisted_chunk.embedding) == 1536
    assert persisted_chunk.embedding == pytest.approx([0.1] * 1536)


@pytest.mark.asyncio
async def test_document_processing_persists_failure_state(
    db_session: AsyncSession,
) -> None:
    file_content = create_docx("Document content for failure testing.")
    storage_path = Path(f"documents/{uuid4()}.docx")

    document = Document(
        filename="failure-test.docx",
        storage_path=str(storage_path),
        file_type="docx",
        file_size=len(file_content),
        checksum=hashlib.sha256(file_content).hexdigest(),
    )
    db_session.add(document)
    await db_session.flush()

    service = DocumentProcessingService(
        session=db_session,
        storage=FailingStorage(),
        embedding_provider=FakeEmbeddingProvider(),
    )

    with pytest.raises(DocumentProcessingError):
        await service.process_document(document.id)

    await db_session.refresh(document)

    assert document.status == "failed"
    assert document.error_message == "Stored document could not be read."

    result = await db_session.execute(
        select(Chunk).where(Chunk.document_id == document.id)
    )
    assert result.scalars().all() == []


@pytest.mark.asyncio
async def test_reprocessing_failure_preserves_previous_chunks(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    file_content = create_docx("Document content for reprocessing.")
    storage_path = Path(f"documents/{uuid4()}.docx")

    document = Document(
        filename="reprocessing-test.docx",
        storage_path=str(storage_path),
        file_type="docx",
        file_size=len(file_content),
        checksum=hashlib.sha256(file_content).hexdigest(),
        status="failed",
    )
    db_session.add(document)
    await db_session.flush()

    previous_chunk = Chunk(
        document_id=document.id,
        content="Previously persisted content.",
        chunk_index=0,
        page_number=1,
        token_count=3,
        embedding=[0.2] * 1536,
    )
    db_session.add(previous_chunk)
    await db_session.flush()

    previous_chunk_id = previous_chunk.id

    async def return_invalid_chunks(
        content: bytes,
        filename: str,
        token_counter: TokenCounter,
    ) -> tuple[DocumentChunk, ...]:
        return (
            DocumentChunk(
                content="Invalid chunk.",
                chunk_index=-1,
                page_number=1,
                token_count=2,
            ),
        )

    monkeypatch.setattr(
        "knowledge_base_rag.documents.processing_service.process_document_content",
        return_invalid_chunks,
    )

    service = DocumentProcessingService(
        session=db_session,
        storage=FakeStorage(file_content),
        embedding_provider=FakeEmbeddingProvider(),
    )

    with pytest.raises(DocumentProcessingError):
        await service.process_document(document.id)

    await db_session.refresh(document)

    assert document.status == "failed"
    assert document.error_message == "Document processing failed."

    result = await db_session.execute(
        select(Chunk)
        .where(Chunk.document_id == document.id)
        .order_by(Chunk.chunk_index)
    )
    persisted_chunks = result.scalars().all()

    assert len(persisted_chunks) == 1
    assert persisted_chunks[0].id == previous_chunk_id
    assert persisted_chunks[0].content == "Previously persisted content."
