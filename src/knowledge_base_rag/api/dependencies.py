from collections.abc import AsyncGenerator
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from knowledge_base_rag.core.database import get_db_session
from knowledge_base_rag.documents.processing_service import (
    DocumentAIProvider,
    DocumentProcessingService,
)
from knowledge_base_rag.documents.service import DocumentService
from knowledge_base_rag.storage.local import LocalStorage


async def get_document_service(
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> AsyncGenerator[DocumentService, None]:
    yield DocumentService(
        session=session,
        storage=LocalStorage(),
    )


def get_embedding_provider(request: Request) -> DocumentAIProvider:
    return request.app.state.embedding_provider


def get_document_processing_service(
    session: Annotated[AsyncSession, Depends(get_db_session)],
    embedding_provider: Annotated[
        DocumentAIProvider,
        Depends(get_embedding_provider),
    ],
) -> DocumentProcessingService:
    return DocumentProcessingService(
        session=session,
        storage=LocalStorage(),
        embedding_provider=embedding_provider,
    )
