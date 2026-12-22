import asyncio
import logging
from pathlib import Path
from typing import Protocol
from uuid import UUID

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from knowledge_base_rag.documents.extraction import DocumentExtractionError
from knowledge_base_rag.documents.processing import (
    process_document as process_document_content,
)
from knowledge_base_rag.embeddings.base import EmbeddingProvider, TokenCounter
from knowledge_base_rag.embeddings.processing import (
    EmbeddingProcessingError,
    embed_chunks,
)
from knowledge_base_rag.models.chunk import Chunk
from knowledge_base_rag.models.document import Document
from knowledge_base_rag.storage.base import Storage

logger = logging.getLogger(__name__)

NO_EXTRACTABLE_TEXT_MESSAGE = "No extractable text was found in the document."
EXTRACTION_FAILED_MESSAGE = "Document extraction failed."
EMBEDDING_FAILED_MESSAGE = "Document embedding generation failed."
STORAGE_READ_FAILED_MESSAGE = "Stored document could not be read."
PROCESSING_FAILED_MESSAGE = "Document processing failed."


class DocumentAIProvider(EmbeddingProvider, TokenCounter, Protocol):
    """Provider supporting both embedding generation and token counting."""


class DocumentNotFoundError(Exception):
    """Raised when the requested document does not exist."""


class DocumentProcessingConflictError(Exception):
    """Raised when the document cannot be processed in its current state."""


class DocumentProcessingError(Exception):
    """Raised when document processing fails."""


class DocumentProcessingService:
    def __init__(
        self,
        session: AsyncSession,
        storage: Storage,
        embedding_provider: DocumentAIProvider,
    ) -> None:
        self.session = session
        self.storage = storage
        self.embedding_provider = embedding_provider

    async def process_document(self, document_id: UUID) -> Document:
        result = await self.session.execute(
            select(Document).where(Document.id == document_id).with_for_update()
        )
        document = result.scalar_one_or_none()

        if document is None:
            raise DocumentNotFoundError

        if document.status not in {"uploaded", "failed"}:
            raise DocumentProcessingConflictError

        document.status = "processing"
        document.error_message = None

        try:
            await self.session.commit()
        except asyncio.CancelledError:
            await self._fail_document(
                document_id,
                PROCESSING_FAILED_MESSAGE,
            )
            raise
        except Exception:
            try:
                await self.session.rollback()
            except Exception:
                logger.exception(
                    "Failed to rollback after initial document processing commit."
                )
            raise

        try:
            content = await self.storage.read(Path(document.storage_path))
        except asyncio.CancelledError:
            await self._fail_document(
                document_id,
                STORAGE_READ_FAILED_MESSAGE,
            )
            raise
        except Exception as exc:
            await self._fail_document(
                document_id,
                STORAGE_READ_FAILED_MESSAGE,
            )
            raise DocumentProcessingError("Document processing failed.") from exc

        try:
            chunks = await process_document_content(
                content=content,
                filename=document.filename,
                token_counter=self.embedding_provider,
            )
        except asyncio.CancelledError:
            await self._fail_document(
                document_id,
                EXTRACTION_FAILED_MESSAGE,
            )
            raise
        except DocumentExtractionError as exc:
            await self._fail_document(
                document_id,
                EXTRACTION_FAILED_MESSAGE,
            )
            raise DocumentProcessingError("Document processing failed.") from exc
        except Exception as exc:
            await self._fail_document(
                document_id,
                PROCESSING_FAILED_MESSAGE,
            )
            raise DocumentProcessingError("Document processing failed.") from exc

        if not chunks:
            await self._fail_document(
                document_id,
                NO_EXTRACTABLE_TEXT_MESSAGE,
            )
            raise DocumentProcessingError("Document processing failed.")

        try:
            embedded_chunks = await embed_chunks(
                chunks=chunks,
                embedding_provider=self.embedding_provider,
            )
        except asyncio.CancelledError:
            await self._fail_document(
                document_id,
                EMBEDDING_FAILED_MESSAGE,
            )
            raise
        except EmbeddingProcessingError as exc:
            await self._fail_document(
                document_id,
                EMBEDDING_FAILED_MESSAGE,
            )
            raise DocumentProcessingError("Document processing failed.") from exc
        except Exception as exc:
            await self._fail_document(
                document_id,
                EMBEDDING_FAILED_MESSAGE,
            )
            raise DocumentProcessingError("Document processing failed.") from exc

        try:
            await self.session.execute(
                delete(Chunk).where(Chunk.document_id == document_id)
            )

            self.session.add_all(
                [
                    Chunk(
                        document_id=document_id,
                        content=chunk.content,
                        chunk_index=chunk.chunk_index,
                        page_number=chunk.page_number,
                        token_count=chunk.token_count,
                        embedding=embedding,
                    )
                    for chunk, embedding in embedded_chunks
                ]
            )

            document.status = "ready"
            document.error_message = None

            await self.session.commit()

        except asyncio.CancelledError:
            await self._fail_document(
                document_id,
                PROCESSING_FAILED_MESSAGE,
            )
            raise
        except Exception as exc:
            try:
                await self.session.rollback()
            except Exception:
                logger.exception(
                    "Failed to rollback after document persistence failure."
                )

            await self._fail_document(document_id, PROCESSING_FAILED_MESSAGE)
            raise DocumentProcessingError("Document processing failed.") from exc

        return document

    async def _fail_document(
        self,
        document_id: UUID,
        error_message: str,
    ) -> None:
        try:
            await self.session.rollback()

            document = await self.session.get(Document, document_id)
            if document is None:
                return

            document.status = "failed"
            document.error_message = error_message

            await self.session.commit()

        except asyncio.CancelledError:
            try:
                await self.session.rollback()
            except Exception:
                logger.exception(
                    "Failed to rollback after document failure state cancellation."
                )
            raise
        except Exception:
            try:
                await self.session.rollback()
            except Exception:
                logger.exception(
                    "Failed to rollback after document failure state persistence."
                )

            logger.exception("Failed to persist document processing failure state.")
