from datetime import UTC, datetime
from uuid import uuid4

import pytest
from pydantic import ValidationError

from knowledge_base_rag.conversations.schemas import (
    ConversationCreate,
    ConversationDocumentResponse,
    ConversationResponse,
    ConversationUpdate,
    MessageCreate,
    MessageResponse,
)


def test_conversation_create_with_title() -> None:
    schema = ConversationCreate(title="Research")

    assert schema.title == "Research"


def test_conversation_create_without_title() -> None:
    schema = ConversationCreate()

    assert schema.title is None


def test_conversation_create_rejects_long_title() -> None:
    with pytest.raises(ValidationError):
        ConversationCreate(title="a" * 256)


def test_conversation_update_with_title() -> None:
    schema = ConversationUpdate(title="Updated")

    assert schema.title == "Updated"


def test_conversation_update_rejects_missing_title() -> None:
    with pytest.raises(ValidationError):
        ConversationUpdate()


def test_conversation_response_from_attributes() -> None:
    now = datetime.now(UTC)
    conversation_id = uuid4()

    class ConversationStub:
        id = conversation_id
        title = "Research"
        created_at = now
        updated_at = now

    schema = ConversationResponse.model_validate(ConversationStub())

    assert schema.id == conversation_id
    assert schema.title == "Research"
    assert schema.created_at == now
    assert schema.updated_at == now


def test_conversation_document_response_from_attributes() -> None:
    now = datetime.now(UTC)
    document_id = uuid4()

    class DocumentStub:
        id = document_id
        filename = "report.pdf"
        file_type = "pdf"
        file_size = 1024
        status = "ready"
        created_at = now

    schema = ConversationDocumentResponse.model_validate(DocumentStub())

    assert schema.id == document_id
    assert schema.filename == "report.pdf"
    assert schema.file_type == "pdf"
    assert schema.file_size == 1024
    assert schema.status == "ready"
    assert schema.created_at == now


def test_message_create_with_content() -> None:
    schema = MessageCreate(content="What is RAG?")

    assert schema.content == "What is RAG?"


def test_message_create_rejects_empty_content() -> None:
    with pytest.raises(ValidationError):
        MessageCreate(content="")


def test_message_create_allows_whitespace_only_content() -> None:
    schema = MessageCreate(content="   ")

    assert schema.content == "   "


def test_message_response_from_attributes() -> None:
    now = datetime.now(UTC)
    message_id = uuid4()
    conversation_id = uuid4()

    message = type(
        "MessageStub",
        (),
        {
            "id": message_id,
            "conversation_id": conversation_id,
            "role": "user",
            "content": "What is RAG?",
            "created_at": now,
        },
    )()

    schema = MessageResponse.model_validate(message)

    assert schema.id == message_id
    assert schema.conversation_id == conversation_id
    assert schema.role == "user"
    assert schema.content == "What is RAG?"
    assert schema.created_at == now
