import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from knowledge_base_rag.documents.chunking import DocumentChunk
from knowledge_base_rag.documents.extraction import DocumentExtractionError
from knowledge_base_rag.documents.processing_service import (
    EMBEDDING_FAILED_MESSAGE,
    EXTRACTION_FAILED_MESSAGE,
    NO_EXTRACTABLE_TEXT_MESSAGE,
    PROCESSING_FAILED_MESSAGE,
    STORAGE_READ_FAILED_MESSAGE,
    DocumentNotFoundError,
    DocumentProcessingConflictError,
    DocumentProcessingError,
    DocumentProcessingService,
)
from knowledge_base_rag.embeddings.base import (
    EmbeddingProvider,
    TokenCounter,
)
from knowledge_base_rag.embeddings.processing import EmbeddingProcessingError
from knowledge_base_rag.models.chunk import Chunk
from knowledge_base_rag.models.document import Document
from knowledge_base_rag.storage.base import Storage


@pytest.fixture
def document() -> Document:
    return Document(
        id=uuid4(),
        filename="report.pdf",
        storage_path="/tmp/report.pdf",
        file_type="pdf",
        file_size=1024,
        checksum="a" * 64,
        status="uploaded",
    )


@pytest.fixture
def chunks() -> tuple[DocumentChunk, ...]:
    return (
        DocumentChunk(
            content="First chunk",
            chunk_index=0,
            page_number=1,
            token_count=10,
        ),
        DocumentChunk(
            content="Second chunk",
            chunk_index=1,
            page_number=2,
            token_count=12,
        ),
    )


@pytest.fixture
def session(document: Document) -> AsyncMock:
    result = MagicMock()
    result.scalar_one_or_none.return_value = document

    session = AsyncMock(spec=AsyncSession)
    session.execute.return_value = result
    session.get.return_value = document

    return session


@pytest.fixture
def storage() -> AsyncMock:
    storage = AsyncMock(spec=Storage)
    storage.read.return_value = b"document content"
    return storage


@pytest.fixture
def embedding_provider() -> AsyncMock:
    class FakeEmbeddingProvider:
        async def embed_documents(
            self,
            texts: list[str],
        ) -> list[list[float]]:
            return []

        async def embed_query(self, text: str) -> list[float]:
            return []

        async def count_tokens(self, text: str) -> int:
            return 10

    provider = AsyncMock(spec=FakeEmbeddingProvider)
    provider.embed_documents.return_value = [
        [0.1] * 1536,
        [0.2] * 1536,
    ]
    return provider


@pytest.fixture
def service(
    session: AsyncMock,
    storage: AsyncMock,
    embedding_provider: AsyncMock,
) -> DocumentProcessingService:
    return DocumentProcessingService(
        session=session,
        storage=storage,
        embedding_provider=embedding_provider,
    )


@pytest.mark.asyncio
async def test_process_document_persists_chunks_and_marks_document_ready(
    service: DocumentProcessingService,
    session: AsyncMock,
    storage: AsyncMock,
    embedding_provider: AsyncMock,
    document: Document,
    chunks: tuple[DocumentChunk, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_process_document(
        content: bytes,
        filename: str,
        token_counter: object,
    ) -> tuple[DocumentChunk, ...]:
        assert content == b"document content"
        assert filename == document.filename
        assert token_counter is embedding_provider
        return chunks

    async def fake_embed_chunks(
        chunks: tuple[DocumentChunk, ...],
        embedding_provider: EmbeddingProvider,
    ) -> tuple[tuple[DocumentChunk, list[float]], ...]:
        return (
            (chunks[0], [0.1] * 1536),
            (chunks[1], [0.2] * 1536),
        )

    monkeypatch.setattr(
        "knowledge_base_rag.documents.processing_service.process_document_content",
        fake_process_document,
    )
    monkeypatch.setattr(
        "knowledge_base_rag.documents.processing_service.embed_chunks",
        fake_embed_chunks,
    )

    result = await service.process_document(document.id)

    assert result is document
    assert document.status == "ready"
    assert document.error_message is None

    storage.read.assert_awaited_once_with(Path(document.storage_path))
    embedding_provider.count_tokens.assert_not_awaited()
    embedding_provider.embed_documents.assert_not_awaited()

    session.execute.assert_awaited()
    session.commit.assert_awaited()
    session.add_all.assert_called_once()

    persisted_chunks = session.add_all.call_args.args[0]

    assert len(persisted_chunks) == 2
    assert all(isinstance(chunk, Chunk) for chunk in persisted_chunks)

    assert [chunk.content for chunk in persisted_chunks] == [
        "First chunk",
        "Second chunk",
    ]
    assert [chunk.chunk_index for chunk in persisted_chunks] == [0, 1]
    assert [chunk.page_number for chunk in persisted_chunks] == [1, 2]
    assert [chunk.token_count for chunk in persisted_chunks] == [10, 12]
    assert [chunk.embedding for chunk in persisted_chunks] == [
        [0.1] * 1536,
        [0.2] * 1536,
    ]


@pytest.mark.asyncio
async def test_process_document_marks_document_failed_when_initial_commit_is_cancelled(
    service: DocumentProcessingService,
    session: AsyncMock,
    storage: AsyncMock,
    document: Document,
) -> None:
    session.commit.side_effect = [
        asyncio.CancelledError,
        None,
    ]

    with pytest.raises(asyncio.CancelledError):
        await service.process_document(document.id)

    assert document.status == "failed"
    assert document.error_message == PROCESSING_FAILED_MESSAGE

    assert session.commit.await_count == 2
    session.rollback.assert_awaited_once()
    storage.read.assert_not_awaited()
    session.add_all.assert_not_called()


@pytest.mark.asyncio
async def test_process_document_rejects_document_already_processing(
    service: DocumentProcessingService,
    session: AsyncMock,
    storage: AsyncMock,
    document: Document,
) -> None:
    document.status = "processing"

    with pytest.raises(DocumentProcessingConflictError):
        await service.process_document(document.id)

    session.commit.assert_not_awaited()
    session.add_all.assert_not_called()
    storage.read.assert_not_awaited()


@pytest.mark.asyncio
async def test_process_document_rejects_document_already_ready(
    service: DocumentProcessingService,
    session: AsyncMock,
    storage: AsyncMock,
    document: Document,
) -> None:
    document.status = "ready"

    with pytest.raises(DocumentProcessingConflictError):
        await service.process_document(document.id)

    session.commit.assert_not_awaited()
    session.add_all.assert_not_called()
    storage.read.assert_not_awaited()


@pytest.mark.asyncio
async def test_process_document_raises_not_found_when_document_does_not_exist(
    service: DocumentProcessingService,
    session: AsyncMock,
    storage: AsyncMock,
) -> None:
    result = MagicMock()
    result.scalar_one_or_none.return_value = None
    session.execute.return_value = result

    with pytest.raises(DocumentNotFoundError):
        await service.process_document(uuid4())

    session.commit.assert_not_awaited()
    session.add_all.assert_not_called()
    storage.read.assert_not_awaited()


@pytest.mark.asyncio
async def test_process_document_marks_document_failed_when_storage_read_fails(
    service: DocumentProcessingService,
    session: AsyncMock,
    storage: AsyncMock,
    document: Document,
) -> None:
    storage.read.side_effect = OSError("Internal storage error")

    with pytest.raises(DocumentProcessingError) as exc_info:
        await service.process_document(document.id)

    assert isinstance(exc_info.value.__cause__, OSError)
    assert document.status == "failed"
    assert document.error_message == STORAGE_READ_FAILED_MESSAGE

    session.commit.assert_awaited()
    session.rollback.assert_awaited()
    session.add_all.assert_not_called()


@pytest.mark.asyncio
async def test_process_document_marks_document_failed_when_storage_read_is_cancelled(
    service: DocumentProcessingService,
    session: AsyncMock,
    storage: AsyncMock,
    document: Document,
) -> None:
    storage.read.side_effect = asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await service.process_document(document.id)

    assert document.status == "failed"
    assert document.error_message == STORAGE_READ_FAILED_MESSAGE

    assert session.commit.await_count == 2
    session.rollback.assert_awaited()
    session.add_all.assert_not_called()


@pytest.mark.asyncio
async def test_process_document_marks_document_failed_when_extraction_fails(
    service: DocumentProcessingService,
    session: AsyncMock,
    storage: AsyncMock,
    document: Document,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fail_extraction(
        content: bytes,
        filename: str,
        token_counter: object,
    ) -> tuple[DocumentChunk, ...]:
        raise DocumentExtractionError("Internal extraction details")

    monkeypatch.setattr(
        "knowledge_base_rag.documents.processing_service.process_document_content",
        fail_extraction,
    )

    with pytest.raises(DocumentProcessingError) as exc_info:
        await service.process_document(document.id)

    assert isinstance(exc_info.value.__cause__, DocumentExtractionError)
    assert document.status == "failed"
    assert document.error_message == EXTRACTION_FAILED_MESSAGE

    session.commit.assert_awaited()
    session.add_all.assert_not_called()


@pytest.mark.asyncio
async def test_process_document_marks_document_failed_when_extraction_is_cancelled(
    service: DocumentProcessingService,
    session: AsyncMock,
    document: Document,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def cancel_extraction(
        content: bytes,
        filename: str,
        token_counter: object,
    ) -> tuple[DocumentChunk, ...]:
        raise asyncio.CancelledError

    monkeypatch.setattr(
        "knowledge_base_rag.documents.processing_service.process_document_content",
        cancel_extraction,
    )

    with pytest.raises(asyncio.CancelledError):
        await service.process_document(document.id)

    assert document.status == "failed"
    assert document.error_message == EXTRACTION_FAILED_MESSAGE

    assert session.commit.await_count == 2
    session.rollback.assert_awaited_once()
    session.add_all.assert_not_called()


@pytest.mark.asyncio
async def test_process_document_fails_when_no_chunks_are_extracted(
    service: DocumentProcessingService,
    session: AsyncMock,
    storage: AsyncMock,
    embedding_provider: AsyncMock,
    document: Document,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def return_empty_chunks(
        content: bytes,
        filename: str,
        token_counter: object,
    ) -> tuple[DocumentChunk, ...]:
        return ()

    monkeypatch.setattr(
        "knowledge_base_rag.documents.processing_service.process_document_content",
        return_empty_chunks,
    )

    with pytest.raises(DocumentProcessingError):
        await service.process_document(document.id)

    assert document.status == "failed"
    assert document.error_message == NO_EXTRACTABLE_TEXT_MESSAGE

    embedding_provider.embed_documents.assert_not_awaited()
    session.add_all.assert_not_called()


@pytest.mark.asyncio
async def test_process_document_marks_document_failed_when_embedding_fails(
    service: DocumentProcessingService,
    session: AsyncMock,
    embedding_provider: AsyncMock,
    document: Document,
    chunks: tuple[DocumentChunk, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def return_chunks(
        content: bytes,
        filename: str,
        token_counter: object,
    ) -> tuple[DocumentChunk, ...]:
        return chunks

    async def fail_embedding(
        chunks: tuple[DocumentChunk, ...],
        embedding_provider: EmbeddingProvider,
    ) -> tuple[tuple[DocumentChunk, list[float]], ...]:
        raise EmbeddingProcessingError("Internal embedding details")

    monkeypatch.setattr(
        "knowledge_base_rag.documents.processing_service.process_document_content",
        return_chunks,
    )
    monkeypatch.setattr(
        "knowledge_base_rag.documents.processing_service.embed_chunks",
        fail_embedding,
    )

    with pytest.raises(DocumentProcessingError) as exc_info:
        await service.process_document(document.id)

    assert isinstance(exc_info.value.__cause__, EmbeddingProcessingError)
    assert document.status == "failed"
    assert document.error_message == EMBEDDING_FAILED_MESSAGE

    session.add_all.assert_not_called()


@pytest.mark.asyncio
async def test_process_document_marks_document_failed_when_embedding_is_cancelled(
    service: DocumentProcessingService,
    session: AsyncMock,
    document: Document,
    chunks: tuple[DocumentChunk, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def return_chunks(
        content: bytes,
        filename: str,
        token_counter: TokenCounter,
    ) -> tuple[DocumentChunk, ...]:
        return chunks

    async def cancel_embedding(
        chunks: tuple[DocumentChunk, ...],
        embedding_provider: EmbeddingProvider,
    ) -> tuple[tuple[DocumentChunk, list[float]], ...]:
        raise asyncio.CancelledError

    monkeypatch.setattr(
        "knowledge_base_rag.documents.processing_service.process_document_content",
        return_chunks,
    )
    monkeypatch.setattr(
        "knowledge_base_rag.documents.processing_service.embed_chunks",
        cancel_embedding,
    )

    with pytest.raises(asyncio.CancelledError):
        await service.process_document(document.id)

    assert document.status == "failed"
    assert document.error_message == EMBEDDING_FAILED_MESSAGE

    assert session.commit.await_count == 2
    session.rollback.assert_awaited_once()
    session.add_all.assert_not_called()


@pytest.mark.asyncio
async def test_process_document_marks_document_failed_when_persistence_fails(
    service: DocumentProcessingService,
    session: AsyncMock,
    document: Document,
    chunks: tuple[DocumentChunk, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def return_chunks(
        content: bytes,
        filename: str,
        token_counter: TokenCounter,
    ) -> tuple[DocumentChunk, ...]:
        return chunks

    async def return_embedded_chunks(
        chunks: tuple[DocumentChunk, ...],
        embedding_provider: EmbeddingProvider,
    ) -> tuple[tuple[DocumentChunk, list[float]], ...]:
        return tuple((chunk, [0.1] * 1536) for chunk in chunks)

    monkeypatch.setattr(
        "knowledge_base_rag.documents.processing_service.process_document_content",
        return_chunks,
    )
    monkeypatch.setattr(
        "knowledge_base_rag.documents.processing_service.embed_chunks",
        return_embedded_chunks,
    )

    session.commit.side_effect = [
        None,
        RuntimeError("Database persistence failed"),
        None,
    ]

    with pytest.raises(DocumentProcessingError) as exc_info:
        await service.process_document(document.id)

    assert isinstance(exc_info.value.__cause__, RuntimeError)
    assert document.status == "failed"
    assert document.error_message == PROCESSING_FAILED_MESSAGE

    session.rollback.assert_awaited()
    session.add_all.assert_called_once()


@pytest.mark.asyncio
async def test_process_document_preserves_error_when_persistence_rollback_fails(
    service: DocumentProcessingService,
    session: AsyncMock,
    document: Document,
    chunks: tuple[DocumentChunk, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def return_chunks(
        content: bytes,
        filename: str,
        token_counter: TokenCounter,
    ) -> tuple[DocumentChunk, ...]:
        return chunks

    async def return_embedded_chunks(
        chunks: tuple[DocumentChunk, ...],
        embedding_provider: EmbeddingProvider,
    ) -> list:
        return [(chunk, [0.1] * 1536) for chunk in chunks]

    monkeypatch.setattr(
        "knowledge_base_rag.documents.processing_service.process_document_content",
        return_chunks,
    )
    monkeypatch.setattr(
        "knowledge_base_rag.documents.processing_service.embed_chunks",
        return_embedded_chunks,
    )

    session.commit.side_effect = [
        None,
        RuntimeError("Original persistence error"),
        None,
    ]
    session.rollback.side_effect = [
        RuntimeError("Rollback failed"),
        None,
    ]

    with pytest.raises(DocumentProcessingError) as exc_info:
        await service.process_document(document.id)

    assert isinstance(exc_info.value.__cause__, RuntimeError)
    assert str(exc_info.value.__cause__) == "Original persistence error"
    assert document.status == "failed"
    assert document.error_message == PROCESSING_FAILED_MESSAGE
    assert session.rollback.await_count == 2


@pytest.mark.asyncio
async def test_process_document_marks_document_failed_when_persistence_is_cancelled(
    service: DocumentProcessingService,
    session: AsyncMock,
    document: Document,
    chunks: tuple[DocumentChunk, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def return_chunks(
        content: bytes,
        filename: str,
        token_counter: TokenCounter,
    ) -> tuple[DocumentChunk, ...]:
        return chunks

    async def return_embedded_chunks(
        chunks: tuple[DocumentChunk, ...],
        embedding_provider: EmbeddingProvider,
    ) -> tuple[tuple[DocumentChunk, list[float]], ...]:
        return tuple((chunk, [0.1] * 1536) for chunk in chunks)

    monkeypatch.setattr(
        "knowledge_base_rag.documents.processing_service.process_document_content",
        return_chunks,
    )
    monkeypatch.setattr(
        "knowledge_base_rag.documents.processing_service.embed_chunks",
        return_embedded_chunks,
    )

    session.commit.side_effect = [
        None,
        asyncio.CancelledError,
        None,
    ]

    with pytest.raises(asyncio.CancelledError):
        await service.process_document(document.id)

    assert document.status == "failed"
    assert document.error_message == PROCESSING_FAILED_MESSAGE

    assert session.commit.await_count == 3
    session.rollback.assert_awaited_once()
    session.add_all.assert_called_once()


@pytest.mark.asyncio
async def test_reprocessing_failure_rolls_back_previous_chunk_deletion(
    service: DocumentProcessingService,
    session: AsyncMock,
    document: Document,
    chunks: tuple[DocumentChunk, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document.status = "failed"

    async def return_chunks(
        content: bytes,
        filename: str,
        token_counter: TokenCounter,
    ) -> tuple[DocumentChunk, ...]:
        return chunks

    async def return_embedded_chunks(
        chunks: tuple[DocumentChunk, ...],
        embedding_provider: EmbeddingProvider,
    ) -> tuple[tuple[DocumentChunk, list[float]], ...]:
        return tuple((chunk, [0.1] * 1536) for chunk in chunks)

    monkeypatch.setattr(
        "knowledge_base_rag.documents.processing_service.process_document_content",
        return_chunks,
    )
    monkeypatch.setattr(
        "knowledge_base_rag.documents.processing_service.embed_chunks",
        return_embedded_chunks,
    )

    session.commit.side_effect = [
        None,
        RuntimeError("Database persistence failed"),
        None,
    ]

    with pytest.raises(DocumentProcessingError):
        await service.process_document(document.id)

    delete_call = session.execute.call_args_list[-1]
    assert delete_call is not None

    session.rollback.assert_awaited()
    assert document.status == "failed"
    assert document.error_message == PROCESSING_FAILED_MESSAGE


@pytest.mark.asyncio
async def test_process_document_preserves_original_error_on_failed_commit(
    service: DocumentProcessingService,
    session: AsyncMock,
    storage: AsyncMock,
    document: Document,
) -> None:
    storage.read.side_effect = OSError("Original storage error")

    session.commit.side_effect = [
        None,
        RuntimeError("Failure state commit failed"),
    ]

    with pytest.raises(DocumentProcessingError) as exc_info:
        await service.process_document(document.id)

    assert isinstance(exc_info.value.__cause__, OSError)
    assert str(exc_info.value.__cause__) == "Original storage error"

    session.rollback.assert_awaited()
    assert session.commit.await_count == 2


@pytest.mark.asyncio
async def test_process_document_propagates_cancelled_failure_state_commit(
    service: DocumentProcessingService,
    session: AsyncMock,
    storage: AsyncMock,
    document: Document,
) -> None:
    storage.read.side_effect = OSError("Original storage error")

    session.commit.side_effect = [
        None,
        asyncio.CancelledError,
    ]

    with pytest.raises(asyncio.CancelledError):
        await service.process_document(document.id)

    assert document.status == "failed"
    assert document.error_message == STORAGE_READ_FAILED_MESSAGE

    assert session.commit.await_count == 2
    assert session.rollback.await_count == 2


@pytest.mark.asyncio
async def test_process_document_stops_when_initial_commit_fails(
    service: DocumentProcessingService,
    session: AsyncMock,
    storage: AsyncMock,
    embedding_provider: AsyncMock,
    document: Document,
) -> None:
    session.commit.side_effect = RuntimeError("Initial commit failed")

    with pytest.raises(RuntimeError, match="Initial commit failed"):
        await service.process_document(document.id)

    storage.read.assert_not_awaited()
    embedding_provider.embed_documents.assert_not_awaited()
    session.add_all.assert_not_called()


@pytest.mark.asyncio
async def test_process_document_preserves_error_when_initial_rollback_fails(
    service: DocumentProcessingService,
    session: AsyncMock,
    storage: AsyncMock,
    embedding_provider: AsyncMock,
    document: Document,
) -> None:
    session.commit.side_effect = RuntimeError("Initial commit failed")
    session.rollback.side_effect = RuntimeError("Initial rollback failed")

    with pytest.raises(RuntimeError, match="Initial commit failed"):
        await service.process_document(document.id)

    assert session.rollback.await_count == 1
    storage.read.assert_not_awaited()
    embedding_provider.embed_documents.assert_not_awaited()
    session.add_all.assert_not_called()


@pytest.mark.asyncio
async def test_process_document_preserves_original_error_when_failure_rollback_fails(
    service: DocumentProcessingService,
    session: AsyncMock,
    storage: AsyncMock,
    document: Document,
) -> None:
    storage.read.side_effect = OSError("Original storage error")
    session.rollback.side_effect = [
        RuntimeError("First rollback failed"),
        None,
    ]

    with pytest.raises(DocumentProcessingError) as exc_info:
        await service.process_document(document.id)

    assert isinstance(exc_info.value.__cause__, OSError)
    assert str(exc_info.value.__cause__) == "Original storage error"

    assert session.rollback.await_count == 2
    assert session.commit.await_count == 1


@pytest.mark.asyncio
async def test_process_document_preserves_error_when_both_failure_rollbacks_fail(
    service: DocumentProcessingService,
    session: AsyncMock,
    storage: AsyncMock,
    document: Document,
) -> None:
    storage.read.side_effect = OSError("Original storage error")
    session.rollback.side_effect = [
        RuntimeError("First rollback failed"),
        RuntimeError("Second rollback failed"),
    ]

    with pytest.raises(DocumentProcessingError) as exc_info:
        await service.process_document(document.id)

    assert isinstance(exc_info.value.__cause__, OSError)
    assert str(exc_info.value.__cause__) == "Original storage error"
    assert session.rollback.await_count == 2
    assert session.commit.await_count == 1


@pytest.mark.asyncio
async def test_process_document_propagates_cancellation_when_failure_rollback_fails(
    service: DocumentProcessingService,
    session: AsyncMock,
    storage: AsyncMock,
    document: Document,
) -> None:
    storage.read.side_effect = OSError("Original storage error")

    session.commit.side_effect = [
        None,
        asyncio.CancelledError,
    ]
    session.rollback.side_effect = asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await service.process_document(document.id)

    assert session.commit.await_count == 1
    assert session.rollback.await_count == 2
