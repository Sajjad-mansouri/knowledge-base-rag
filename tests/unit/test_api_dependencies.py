from fastapi import FastAPI, Request

from knowledge_base_rag.api.dependencies import (
    get_conversation_application_service,
    get_conversation_service,
    get_embedding_provider,
    get_generation_provider,
    get_generation_token_counter,
    get_rag_service,
    get_retrieval_service,
)
from knowledge_base_rag.conversations.application_service import (
    ConversationApplicationService,
)
from knowledge_base_rag.conversations.service import ConversationService
from knowledge_base_rag.core.config import get_settings
from knowledge_base_rag.generation.service import RAGService
from knowledge_base_rag.retrieval.repository import SQLAlchemyRetrievalRepository
from knowledge_base_rag.retrieval.service import RetrievalService


class FakeEmbeddingProvider:
    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return []

    async def embed_query(self, text: str) -> list[float]:
        return []


def test_get_embedding_provider_returns_application_instance() -> None:
    app = FastAPI()
    provider = FakeEmbeddingProvider()
    app.state.embedding_provider = provider

    request = Request({"type": "http", "app": app})

    result = get_embedding_provider(request)

    assert result is provider


def test_get_generation_provider_returns_application_instance() -> None:
    app = FastAPI()
    provider = object()
    app.state.generation_provider = provider

    request = Request({"type": "http", "app": app})

    result = get_generation_provider(request)

    assert result is provider


def test_get_generation_token_counter_returns_generation_provider() -> None:
    app = FastAPI()
    provider = object()
    app.state.generation_provider = provider

    request = Request({"type": "http", "app": app})

    result = get_generation_token_counter(request)

    assert result is provider


def test_get_retrieval_service_uses_injected_dependencies() -> None:
    session = object()
    embedding_provider = FakeEmbeddingProvider()

    service = get_retrieval_service(
        session=session,
        embedding_provider=embedding_provider,
    )

    assert isinstance(service, RetrievalService)
    assert service.embedding_provider is embedding_provider
    assert isinstance(service.repository, SQLAlchemyRetrievalRepository)
    assert service.repository.session is session


def test_get_rag_service_uses_injected_dependencies() -> None:
    retrieval_service = object()
    generation_provider = object()
    token_counter = object()

    service = get_rag_service(
        retrieval_service=retrieval_service,
        generation_provider=generation_provider,
        token_counter=token_counter,
    )

    assert isinstance(service, RAGService)
    assert service._retrieval_service is retrieval_service
    assert service._generation_provider is generation_provider
    assert service._context_builder._token_counter is token_counter
    assert (
        service._context_builder._max_context_tokens
        == get_settings().rag_max_context_tokens
    )


def test_get_conversation_service_uses_injected_session() -> None:
    session = object()

    service = get_conversation_service(session=session)

    assert isinstance(service, ConversationService)
    assert service.session is session


def test_get_conversation_application_service_uses_injected_dependencies() -> None:
    conversation_service = object()
    message_service = object()
    rag_service = object()

    service = get_conversation_application_service(
        conversation_service=conversation_service,
        message_service=message_service,
        rag_service=rag_service,
    )

    assert isinstance(service, ConversationApplicationService)
    assert service._conversation_service is conversation_service
    assert service._message_service is message_service
    assert service._rag_service is rag_service
