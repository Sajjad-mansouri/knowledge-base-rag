from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from knowledge_base_rag.api.dependencies import (
    get_conversation_application_service,
    get_conversation_service,
    get_message_service,
)
from knowledge_base_rag.conversations.application_service import (
    ConversationAnswer,
    ConversationApplicationService,
)
from knowledge_base_rag.conversations.message_service import MessageService
from knowledge_base_rag.conversations.service import (
    AttachDocumentResult,
    ConversationDocumentNotFoundError,
    ConversationNotFoundError,
    ConversationService,
    DocumentNotFoundError,
)
from knowledge_base_rag.generation.schemas import SourceReference
from knowledge_base_rag.generation.service import RAGError
from knowledge_base_rag.main import app


@pytest.fixture
def conversation_service() -> AsyncMock:
    return AsyncMock(spec=ConversationService)


@pytest.fixture
def client(conversation_service: AsyncMock):
    async def override_conversation_service() -> AsyncMock:
        return conversation_service

    app.dependency_overrides[get_conversation_service] = override_conversation_service

    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.pop(get_conversation_service, None)


@pytest.fixture
def message_service() -> AsyncMock:
    return AsyncMock(spec=MessageService)


@pytest.fixture
def message_client(message_service: AsyncMock):
    async def override_message_service() -> AsyncMock:
        return message_service

    app.dependency_overrides[get_message_service] = override_message_service

    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.pop(get_message_service, None)


@pytest.fixture
def conversation_application_service() -> AsyncMock:
    return AsyncMock(spec=ConversationApplicationService)


@pytest.fixture
def chat_client(
    conversation_application_service: AsyncMock,
):
    async def override_application_service() -> AsyncMock:
        return conversation_application_service

    app.dependency_overrides[get_conversation_application_service] = (
        override_application_service
    )

    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.pop(
            get_conversation_application_service,
            None,
        )


def test_create_conversation_returns_created(
    client: TestClient,
    conversation_service: AsyncMock,
) -> None:
    conversation = SimpleNamespace(
        id="d8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c",
        title="Research documents",
        created_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
    )
    conversation_service.create_conversation.return_value = conversation

    response = client.post(
        "/api/v1/conversations",
        json={"title": "Research documents"},
    )

    assert response.status_code == 201
    assert response.json()["id"] == str(conversation.id)
    assert response.json()["title"] == conversation.title

    conversation_service.create_conversation.assert_awaited_once_with(
        title="Research documents",
    )


def test_create_conversation_without_title(
    client: TestClient,
    conversation_service: AsyncMock,
) -> None:
    conversation = SimpleNamespace(
        id="d8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c",
        title=None,
        created_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
    )
    conversation_service.create_conversation.return_value = conversation

    response = client.post("/api/v1/conversations", json={})

    assert response.status_code == 201
    assert response.json()["title"] is None

    conversation_service.create_conversation.assert_awaited_once_with(
        title=None,
    )


def test_create_conversation_rejects_too_long_title(
    client: TestClient,
    conversation_service: AsyncMock,
) -> None:
    response = client.post(
        "/api/v1/conversations",
        json={"title": "a" * 256},
    )

    assert response.status_code == 422
    conversation_service.create_conversation.assert_not_awaited()


def test_list_conversations_returns_conversations(
    client: TestClient,
    conversation_service: AsyncMock,
) -> None:
    conversations = [
        SimpleNamespace(
            id="d8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c",
            title="Research documents",
            created_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
        ),
        SimpleNamespace(
            id="a8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c",
            title=None,
            created_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
        ),
    ]
    conversation_service.list_conversations.return_value = conversations

    response = client.get("/api/v1/conversations")

    assert response.status_code == 200
    assert len(response.json()) == 2
    assert response.json()[0]["title"] == "Research documents"
    assert response.json()[1]["title"] is None

    conversation_service.list_conversations.assert_awaited_once_with(
        limit=20,
        offset=0,
    )


def test_list_conversations_accepts_pagination_parameters(
    client: TestClient,
    conversation_service: AsyncMock,
) -> None:
    conversation_service.list_conversations.return_value = []

    response = client.get(
        "/api/v1/conversations",
        params={"limit": 10, "offset": 20},
    )

    assert response.status_code == 200
    assert response.json() == []

    conversation_service.list_conversations.assert_awaited_once_with(
        limit=10,
        offset=20,
    )


@pytest.mark.parametrize(
    "limit",
    [0, 101],
)
def test_list_conversations_rejects_invalid_limit(
    client: TestClient,
    conversation_service: AsyncMock,
    limit: int,
) -> None:
    response = client.get(
        "/api/v1/conversations",
        params={"limit": limit},
    )

    assert response.status_code == 422
    conversation_service.list_conversations.assert_not_awaited()


def test_list_conversations_rejects_negative_offset(
    client: TestClient,
    conversation_service: AsyncMock,
) -> None:
    response = client.get(
        "/api/v1/conversations",
        params={"offset": -1},
    )

    assert response.status_code == 422
    conversation_service.list_conversations.assert_not_awaited()


def test_get_conversation_returns_conversation(
    client: TestClient,
    conversation_service: AsyncMock,
) -> None:
    conversation_id = "d8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c"
    conversation = SimpleNamespace(
        id=conversation_id,
        title="Research documents",
        created_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
    )
    conversation_service.get_conversation.return_value = conversation

    response = client.get(f"/api/v1/conversations/{conversation_id}")

    assert response.status_code == 200
    assert response.json()["id"] == conversation_id
    assert response.json()["title"] == "Research documents"

    conversation_service.get_conversation.assert_awaited_once_with(
        UUID(conversation_id)
    )


def test_get_conversation_returns_not_found(
    client: TestClient,
    conversation_service: AsyncMock,
) -> None:
    conversation_id = "d8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c"
    conversation_service.get_conversation.side_effect = ConversationNotFoundError()

    response = client.get(f"/api/v1/conversations/{conversation_id}")

    assert response.status_code == 404
    assert response.json() == {"detail": "Conversation not found."}


def test_get_conversation_rejects_invalid_uuid(
    client: TestClient,
    conversation_service: AsyncMock,
) -> None:
    response = client.get("/api/v1/conversations/not-a-uuid")

    assert response.status_code == 422
    conversation_service.get_conversation.assert_not_awaited()


def test_update_conversation_returns_updated_conversation(
    client: TestClient,
    conversation_service: AsyncMock,
) -> None:
    conversation_id = "d8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c"
    conversation = SimpleNamespace(
        id=conversation_id,
        title="Updated title",
        created_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
    )
    conversation_service.update_conversation.return_value = conversation

    response = client.patch(
        f"/api/v1/conversations/{conversation_id}",
        json={"title": "Updated title"},
    )

    assert response.status_code == 200
    assert response.json()["title"] == "Updated title"

    conversation_service.update_conversation.assert_awaited_once_with(
        conversation_id=UUID(conversation_id),
        title="Updated title",
    )


def test_update_conversation_clears_title(
    client: TestClient,
    conversation_service: AsyncMock,
) -> None:
    conversation_id = "d8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c"
    conversation = SimpleNamespace(
        id=conversation_id,
        title=None,
        created_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
    )
    conversation_service.update_conversation.return_value = conversation

    response = client.patch(
        f"/api/v1/conversations/{conversation_id}",
        json={"title": None},
    )

    assert response.status_code == 200
    assert response.json()["title"] is None

    conversation_service.update_conversation.assert_awaited_once_with(
        conversation_id=UUID(conversation_id),
        title=None,
    )


def test_update_conversation_returns_not_found(
    client: TestClient,
    conversation_service: AsyncMock,
) -> None:
    conversation_id = "d8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c"
    conversation_service.update_conversation.side_effect = ConversationNotFoundError()

    response = client.patch(
        f"/api/v1/conversations/{conversation_id}",
        json={"title": "Updated title"},
    )

    assert response.status_code == 404
    assert response.json() == {"detail": "Conversation not found."}


def test_update_conversation_rejects_missing_title(
    client: TestClient,
    conversation_service: AsyncMock,
) -> None:
    response = client.patch(
        "/api/v1/conversations/d8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c",
        json={},
    )

    assert response.status_code == 422
    conversation_service.update_conversation.assert_not_awaited()


def test_attach_document_returns_created(
    client: TestClient,
    conversation_service: AsyncMock,
) -> None:
    conversation_id = UUID("d8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c")
    document_id = UUID("a8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c")
    document = SimpleNamespace(
        id=document_id,
        filename="report.pdf",
        file_type="pdf",
        file_size=1024,
        status="uploaded",
        created_at=datetime.now(UTC),
    )
    conversation_service.attach_document.return_value = AttachDocumentResult(
        document=document,
        created=True,
    )

    response = client.post(
        f"/api/v1/conversations/{conversation_id}/documents",
        json={"document_id": str(document_id)},
    )

    assert response.status_code == 201
    assert response.json()["id"] == str(document_id)
    assert response.json()["filename"] == "report.pdf"

    conversation_service.attach_document.assert_awaited_once_with(
        conversation_id=conversation_id,
        document_id=document_id,
    )


def test_attach_document_returns_ok_when_already_attached(
    client: TestClient,
    conversation_service: AsyncMock,
) -> None:
    conversation_id = UUID("d8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c")
    document_id = UUID("a8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c")
    document = SimpleNamespace(
        id=document_id,
        filename="report.pdf",
        file_type="pdf",
        file_size=1024,
        status="uploaded",
        created_at=datetime.now(UTC),
    )
    conversation_service.attach_document.return_value = AttachDocumentResult(
        document=document,
        created=False,
    )

    response = client.post(
        f"/api/v1/conversations/{conversation_id}/documents",
        json={"document_id": str(document_id)},
    )

    assert response.status_code == 200
    assert response.json()["id"] == str(document_id)


def test_attach_document_returns_conversation_not_found(
    client: TestClient,
    conversation_service: AsyncMock,
) -> None:
    conversation_service.attach_document.side_effect = ConversationNotFoundError()

    response = client.post(
        "/api/v1/conversations/d8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c/documents",
        json={"document_id": "a8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c"},
    )

    assert response.status_code == 404
    assert response.json() == {"detail": "Conversation not found."}


def test_attach_document_returns_document_not_found(
    client: TestClient,
    conversation_service: AsyncMock,
) -> None:
    conversation_service.attach_document.side_effect = DocumentNotFoundError()

    response = client.post(
        "/api/v1/conversations/d8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c/documents",
        json={"document_id": "a8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c"},
    )

    assert response.status_code == 404
    assert response.json() == {"detail": "Document not found."}


def test_attach_document_rejects_invalid_document_uuid(
    client: TestClient,
    conversation_service: AsyncMock,
) -> None:
    response = client.post(
        "/api/v1/conversations/d8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c/documents",
        json={"document_id": "not-a-uuid"},
    )

    assert response.status_code == 422
    conversation_service.attach_document.assert_not_awaited()


def test_list_conversation_documents_returns_documents(
    client: TestClient,
    conversation_service: AsyncMock,
) -> None:
    conversation_id = UUID("d8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c")
    documents = [
        SimpleNamespace(
            id=UUID("a8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c"),
            filename="report.pdf",
            file_type="pdf",
            file_size=1024,
            status="ready",
            created_at=datetime.now(UTC),
        ),
        SimpleNamespace(
            id=UUID("b8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c"),
            filename="notes.docx",
            file_type="docx",
            file_size=2048,
            status="uploaded",
            created_at=datetime.now(UTC),
        ),
    ]
    conversation_service.list_documents.return_value = documents

    response = client.get(f"/api/v1/conversations/{conversation_id}/documents")

    assert response.status_code == 200
    assert len(response.json()) == 2
    assert response.json()[0]["filename"] == "report.pdf"
    assert response.json()[1]["filename"] == "notes.docx"

    conversation_service.list_documents.assert_awaited_once_with(conversation_id)


def test_list_conversation_documents_returns_empty_list(
    client: TestClient,
    conversation_service: AsyncMock,
) -> None:
    conversation_id = UUID("d8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c")
    conversation_service.list_documents.return_value = []

    response = client.get(f"/api/v1/conversations/{conversation_id}/documents")

    assert response.status_code == 200
    assert response.json() == []


def test_list_conversation_documents_returns_not_found(
    client: TestClient,
    conversation_service: AsyncMock,
) -> None:
    conversation_id = UUID("d8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c")
    conversation_service.list_documents.side_effect = ConversationNotFoundError()

    response = client.get(f"/api/v1/conversations/{conversation_id}/documents")

    assert response.status_code == 404
    assert response.json() == {"detail": "Conversation not found."}


def test_detach_document_returns_no_content(
    client: TestClient,
    conversation_service: AsyncMock,
) -> None:
    conversation_id = UUID("d8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c")
    document_id = UUID("a8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c")

    response = client.delete(
        f"/api/v1/conversations/{conversation_id}/documents/{document_id}"
    )

    assert response.status_code == 204
    assert response.content == b""
    conversation_service.detach_document.assert_awaited_once_with(
        conversation_id=conversation_id,
        document_id=document_id,
    )


def test_detach_document_returns_conversation_not_found(
    client: TestClient,
    conversation_service: AsyncMock,
) -> None:
    conversation_id = UUID("d8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c")
    document_id = UUID("a8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c")
    conversation_service.detach_document.side_effect = ConversationNotFoundError()

    response = client.delete(
        f"/api/v1/conversations/{conversation_id}/documents/{document_id}"
    )

    assert response.status_code == 404
    assert response.json() == {"detail": "Conversation not found."}


def test_detach_document_returns_association_not_found(
    client: TestClient,
    conversation_service: AsyncMock,
) -> None:
    conversation_id = UUID("d8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c")
    document_id = UUID("a8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c")
    conversation_service.detach_document.side_effect = (
        ConversationDocumentNotFoundError()
    )

    response = client.delete(
        f"/api/v1/conversations/{conversation_id}/documents/{document_id}"
    )

    assert response.status_code == 404
    assert response.json() == {
        "detail": "Document is not attached to this conversation."
    }


def test_create_message_returns_created(
    message_client: TestClient,
    message_service: AsyncMock,
) -> None:
    conversation_id = UUID("d8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c")
    message = SimpleNamespace(
        id=UUID("a8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c"),
        conversation_id=conversation_id,
        role="user",
        content="What is RAG?",
        created_at=datetime.now(UTC),
    )
    message_service.create_user_message.return_value = message

    response = message_client.post(
        f"/api/v1/conversations/{conversation_id}/messages",
        json={"content": "What is RAG?"},
    )

    assert response.status_code == 201
    assert response.json()["id"] == str(message.id)
    assert response.json()["conversation_id"] == str(conversation_id)
    assert response.json()["role"] == "user"
    assert response.json()["content"] == "What is RAG?"

    message_service.create_user_message.assert_awaited_once_with(
        conversation_id=conversation_id,
        content="What is RAG?",
    )


def test_create_message_rejects_empty_content(
    message_client: TestClient,
    message_service: AsyncMock,
) -> None:
    response = message_client.post(
        "/api/v1/conversations/d8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c/messages",
        json={"content": ""},
    )

    assert response.status_code == 422
    message_service.create_user_message.assert_not_awaited()


def test_create_message_returns_not_found(
    message_client: TestClient,
    message_service: AsyncMock,
) -> None:
    message_service.create_user_message.side_effect = ConversationNotFoundError()

    response = message_client.post(
        "/api/v1/conversations/d8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c/messages",
        json={"content": "What is RAG?"},
    )

    assert response.status_code == 404
    assert response.json() == {"detail": "Conversation not found."}


def test_list_messages_returns_messages(
    message_client: TestClient,
    message_service: AsyncMock,
) -> None:
    conversation_id = UUID("d8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c")
    messages = [
        SimpleNamespace(
            id=UUID("a8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c"),
            conversation_id=conversation_id,
            role="user",
            content="What is RAG?",
            created_at=datetime.now(UTC),
        ),
        SimpleNamespace(
            id=UUID("b8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c"),
            conversation_id=conversation_id,
            role="assistant",
            content="RAG combines retrieval and generation.",
            created_at=datetime.now(UTC),
        ),
    ]
    message_service.list_messages.return_value = messages

    response = message_client.get(f"/api/v1/conversations/{conversation_id}/messages")

    assert response.status_code == 200
    assert len(response.json()) == 2
    assert response.json()[0]["role"] == "user"
    assert response.json()[1]["role"] == "assistant"
    assert response.json()[1]["content"] == "RAG combines retrieval and generation."

    message_service.list_messages.assert_awaited_once_with(conversation_id)


def test_create_message_does_not_allow_client_to_set_role(
    message_client: TestClient,
    message_service: AsyncMock,
) -> None:
    conversation_id = UUID("d8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c")
    message = SimpleNamespace(
        id=UUID("a8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c"),
        conversation_id=conversation_id,
        role="user",
        content="Forged message",
        created_at=datetime.now(UTC),
    )
    message_service.create_user_message.return_value = message

    response = message_client.post(
        f"/api/v1/conversations/{conversation_id}/messages",
        json={"content": "Forged message", "role": "assistant"},
    )

    assert response.status_code == 201
    assert response.json()["role"] == "user"

    message_service.create_user_message.assert_awaited_once_with(
        conversation_id=conversation_id,
        content="Forged message",
    )


def test_chat_returns_assistant_message_and_sources(
    chat_client: TestClient,
    conversation_application_service: AsyncMock,
) -> None:
    conversation_id = UUID("d8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c")
    message_id = UUID("a8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c")
    document_id = UUID("b8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c")
    chunk_id = UUID("c8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c")

    message = SimpleNamespace(
        id=message_id,
        conversation_id=conversation_id,
        role="assistant",
        content="RAG combines retrieval and generation.",
        created_at=datetime.now(UTC),
    )
    source = SourceReference(
        chunk_id=chunk_id,
        document_id=document_id,
        filename="architecture.pdf",
        chunk_index=0,
        page_number=2,
        similarity=0.95,
    )
    conversation_application_service.answer.return_value = ConversationAnswer(
        message=message,
        sources=(source,),
    )

    response = chat_client.post(
        f"/api/v1/conversations/{conversation_id}/chat",
        json={"content": "What is RAG?"},
    )

    assert response.status_code == 200
    assert response.json()["message"]["id"] == str(message_id)
    assert response.json()["message"]["role"] == "assistant"
    assert response.json()["message"]["content"] == message.content
    assert response.json()["sources"][0]["chunk_id"] == str(chunk_id)
    conversation_application_service.answer.assert_awaited_once_with(
        conversation_id=conversation_id,
        question="What is RAG?",
    )


def test_chat_returns_not_found_for_missing_conversation(
    chat_client: TestClient,
    conversation_application_service: AsyncMock,
) -> None:
    conversation_id = UUID("d8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c")
    conversation_application_service.answer.side_effect = ConversationNotFoundError()

    response = chat_client.post(
        f"/api/v1/conversations/{conversation_id}/chat",
        json={"content": "What is RAG?"},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Conversation not found."
    conversation_application_service.answer.assert_awaited_once()


def test_chat_returns_service_unavailable_on_rag_error(
    chat_client: TestClient,
    conversation_application_service: AsyncMock,
) -> None:
    conversation_id = UUID("d8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c")
    conversation_application_service.answer.side_effect = RAGError(
        "Answer generation failed."
    )

    response = chat_client.post(
        f"/api/v1/conversations/{conversation_id}/chat",
        json={"content": "What is RAG?"},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == ("The AI service is temporarily unavailable.")
    assert "Answer generation failed." not in response.text
    conversation_application_service.answer.assert_awaited_once()


def test_chat_does_not_allow_client_to_set_message_role(
    chat_client: TestClient,
    conversation_application_service: AsyncMock,
) -> None:
    conversation_id = UUID("d8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c")
    message_id = UUID("a8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c")

    message = SimpleNamespace(
        id=message_id,
        conversation_id=conversation_id,
        role="assistant",
        content="RAG combines retrieval and generation.",
        created_at=datetime.now(UTC),
    )
    conversation_application_service.answer.return_value = ConversationAnswer(
        message=message,
        sources=(),
    )

    response = chat_client.post(
        f"/api/v1/conversations/{conversation_id}/chat",
        json={"content": "What is RAG?", "role": "assistant"},
    )

    assert response.status_code == 200
    assert response.json()["sources"] == []
    conversation_application_service.answer.assert_awaited_once_with(
        conversation_id=conversation_id,
        question="What is RAG?",
    )


def test_chat_rejects_empty_content(
    chat_client: TestClient,
    conversation_application_service: AsyncMock,
) -> None:
    response = chat_client.post(
        "/api/v1/conversations/d8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c/chat",
        json={"content": ""},
    )

    assert response.status_code == 422
    conversation_application_service.answer.assert_not_awaited()


def test_chat_rejects_whitespace_only_content(
    chat_client: TestClient,
    conversation_application_service: AsyncMock,
) -> None:
    response = chat_client.post(
        "/api/v1/conversations/d8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c/chat",
        json={"content": "   "},
    )

    assert response.status_code == 422
    conversation_application_service.answer.assert_not_awaited()


def test_chat_serializes_sources_with_unknown_page_number(
    chat_client: TestClient,
    conversation_application_service: AsyncMock,
) -> None:
    conversation_id = UUID("d8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c")
    message_id = UUID("a8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c")

    message = SimpleNamespace(
        id=message_id,
        conversation_id=conversation_id,
        role="assistant",
        content="Generated answer.",
        created_at=datetime.now(UTC),
    )
    source = SourceReference(
        chunk_id=UUID("c8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c"),
        document_id=UUID("b8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c"),
        filename="architecture.docx",
        chunk_index=0,
        page_number=None,
        similarity=0.9,
    )
    conversation_application_service.answer.return_value = ConversationAnswer(
        message=message,
        sources=(source,),
    )

    response = chat_client.post(
        f"/api/v1/conversations/{conversation_id}/chat",
        json={"content": "What is RAG?"},
    )

    assert response.status_code == 200
    assert response.json()["sources"] == [
        {
            "chunk_id": str(source.chunk_id),
            "document_id": str(source.document_id),
            "filename": "architecture.docx",
            "chunk_index": 0,
            "page_number": None,
            "similarity": 0.9,
        }
    ]
