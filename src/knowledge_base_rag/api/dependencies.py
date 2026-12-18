from collections.abc import AsyncGenerator
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from knowledge_base_rag.conversations.application_service import (
    ConversationApplicationService,
)
from knowledge_base_rag.conversations.message_service import MessageService
from knowledge_base_rag.conversations.service import ConversationService
from knowledge_base_rag.core.config import get_settings
from knowledge_base_rag.core.database import get_db_session
from knowledge_base_rag.documents.processing_service import (
    DocumentAIProvider,
    DocumentProcessingService,
)
from knowledge_base_rag.documents.service import DocumentService
from knowledge_base_rag.generation.base import (
    GenerationProvider,
    GenerationTokenCounter,
)
from knowledge_base_rag.generation.context import ContextBuilder
from knowledge_base_rag.generation.service import RAGService
from knowledge_base_rag.retrieval.repository import SQLAlchemyRetrievalRepository
from knowledge_base_rag.retrieval.service import RetrievalService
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


def get_generation_provider(request: Request) -> GenerationProvider:
    return request.app.state.generation_provider


def get_generation_token_counter(request: Request) -> GenerationTokenCounter:
    return request.app.state.generation_provider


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


def get_retrieval_service(
    session: Annotated[AsyncSession, Depends(get_db_session)],
    embedding_provider: Annotated[
        DocumentAIProvider,
        Depends(get_embedding_provider),
    ],
) -> RetrievalService:
    repository = SQLAlchemyRetrievalRepository(session=session)

    return RetrievalService(
        embedding_provider=embedding_provider,
        repository=repository,
    )


def get_rag_service(
    retrieval_service: Annotated[
        RetrievalService,
        Depends(get_retrieval_service),
    ],
    generation_provider: Annotated[
        GenerationProvider,
        Depends(get_generation_provider),
    ],
    token_counter: Annotated[
        GenerationTokenCounter,
        Depends(get_generation_token_counter),
    ],
) -> RAGService:
    settings = get_settings()

    context_builder = ContextBuilder(
        token_counter=token_counter,
        max_context_tokens=settings.rag_max_context_tokens,
    )

    return RAGService(
        retrieval_service=retrieval_service,
        context_builder=context_builder,
        generation_provider=generation_provider,
    )


def get_conversation_service(
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> ConversationService:
    return ConversationService(session=session)


def get_message_service(
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> MessageService:
    return MessageService(session=session)


def get_conversation_application_service(
    conversation_service: Annotated[
        ConversationService,
        Depends(get_conversation_service),
    ],
    message_service: Annotated[
        MessageService,
        Depends(get_message_service),
    ],
    rag_service: Annotated[
        RAGService,
        Depends(get_rag_service),
    ],
) -> ConversationApplicationService:
    return ConversationApplicationService(
        conversation_service=conversation_service,
        message_service=message_service,
        rag_service=rag_service,
    )
