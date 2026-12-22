import asyncio
from datetime import UTC, datetime
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from knowledge_base_rag.conversations.application_service import (
    ConversationApplicationService,
)
from knowledge_base_rag.conversations.message_service import MessageService
from knowledge_base_rag.conversations.service import (
    ConversationNotFoundError,
    ConversationService,
)
from knowledge_base_rag.generation.schemas import RAGResponse, SourceReference
from knowledge_base_rag.generation.service import RAGError, RAGService
from knowledge_base_rag.models.document import Document
from knowledge_base_rag.models.message import Message


@pytest.fixture
def conversation_id():
    return uuid4()


@pytest.fixture
def user_message(conversation_id):
    return Message(
        id=uuid4(),
        conversation_id=conversation_id,
        role="user",
        content="What is the architecture?",
        created_at=datetime.now(UTC),
    )


@pytest.fixture
def assistant_message(conversation_id):
    return Message(
        id=uuid4(),
        conversation_id=conversation_id,
        role="assistant",
        content="The system uses a modular architecture.",
        created_at=datetime.now(UTC),
    )


@pytest.fixture
def conversation_service() -> AsyncMock:
    return AsyncMock(spec=ConversationService)


@pytest.fixture
def message_service() -> AsyncMock:
    return AsyncMock(spec=MessageService)


@pytest.fixture
def rag_service() -> AsyncMock:
    return AsyncMock(spec=RAGService)


@pytest.fixture
def service(
    conversation_service: AsyncMock,
    message_service: AsyncMock,
    rag_service: AsyncMock,
) -> ConversationApplicationService:
    return ConversationApplicationService(
        conversation_service=conversation_service,
        message_service=message_service,
        rag_service=rag_service,
    )


@pytest.mark.asyncio
async def test_answer_successfully(
    service: ConversationApplicationService,
    conversation_service: AsyncMock,
    message_service: AsyncMock,
    rag_service: AsyncMock,
    conversation_id,
    user_message: Message,
    assistant_message: Message,
) -> None:
    ready_document = Document(
        id=uuid4(),
        filename="architecture.pdf",
        storage_path="documents/architecture.pdf",
        file_type="pdf",
        file_size=1024,
        checksum="a" * 64,
        status="ready",
    )
    uploaded_document = Document(
        id=uuid4(),
        filename="draft.pdf",
        storage_path="documents/draft.pdf",
        file_type="pdf",
        file_size=1024,
        checksum="b" * 64,
        status="uploaded",
    )

    conversation_service.list_documents.return_value = [
        ready_document,
        uploaded_document,
    ]
    message_service.create_user_message.return_value = user_message
    message_service.create_assistant_message.return_value = assistant_message

    source = SourceReference(
        chunk_id=uuid4(),
        document_id=ready_document.id,
        filename=ready_document.filename,
        chunk_index=0,
        page_number=1,
        similarity=0.95,
    )
    rag_service.answer.return_value = RAGResponse(
        answer=assistant_message.content,
        behavior="answer",
        sources=(source,),
    )

    result = await service.answer(
        conversation_id=conversation_id,
        question="What is the architecture?",
    )

    assert result.message is assistant_message
    assert result.sources == (source,)

    conversation_service.list_documents.assert_awaited_once_with(conversation_id)
    message_service.create_user_message.assert_awaited_once_with(
        conversation_id=conversation_id,
        content="What is the architecture?",
    )
    rag_service.answer.assert_awaited_once_with(
        question=user_message.content,
        document_ids=[ready_document.id],
    )
    message_service.create_assistant_message.assert_awaited_once_with(
        conversation_id=conversation_id,
        content=assistant_message.content,
    )


@pytest.mark.asyncio
async def test_answer_without_ready_documents(
    service: ConversationApplicationService,
    conversation_service: AsyncMock,
    message_service: AsyncMock,
    rag_service: AsyncMock,
    conversation_id,
    user_message: Message,
    assistant_message: Message,
) -> None:
    uploaded_document = Document(
        id=uuid4(),
        filename="draft.pdf",
        storage_path="documents/draft.pdf",
        file_type="pdf",
        file_size=1024,
        checksum="a" * 64,
        status="uploaded",
    )
    conversation_service.list_documents.return_value = [uploaded_document]
    message_service.create_user_message.return_value = user_message
    message_service.create_assistant_message.return_value = assistant_message
    rag_service.answer.return_value = RAGResponse(
        answer="No sufficient context.",
        behavior="abstain",
        sources=(),
    )

    await service.answer(
        conversation_id=conversation_id,
        question="What is the architecture?",
    )

    rag_service.answer.assert_awaited_once_with(
        question=user_message.content,
        document_ids=[],
    )
    message_service.create_assistant_message.assert_awaited_once()


@pytest.mark.asyncio
async def test_answer_raises_when_conversation_not_found(
    service: ConversationApplicationService,
    conversation_service: AsyncMock,
    message_service: AsyncMock,
    rag_service: AsyncMock,
    conversation_id,
) -> None:
    conversation_service.list_documents.side_effect = ConversationNotFoundError

    with pytest.raises(ConversationNotFoundError):
        await service.answer(
            conversation_id=conversation_id,
            question="Question",
        )

    message_service.create_user_message.assert_not_awaited()
    rag_service.answer.assert_not_awaited()
    message_service.create_assistant_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_answer_does_not_save_assistant_message_when_rag_fails(
    service: ConversationApplicationService,
    conversation_service: AsyncMock,
    message_service: AsyncMock,
    rag_service: AsyncMock,
    conversation_id,
    user_message: Message,
) -> None:
    conversation_service.list_documents.return_value = []
    message_service.create_user_message.return_value = user_message
    rag_service.answer.side_effect = RAGError("Generation failed.")

    with pytest.raises(RAGError, match="Generation failed"):
        await service.answer(
            conversation_id=conversation_id,
            question="Question",
        )

    message_service.create_user_message.assert_awaited_once()
    message_service.create_assistant_message.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stage",
    [
        "list_documents",
        "create_user_message",
        "rag_answer",
        "create_assistant_message",
    ],
)
async def test_answer_propagates_cancellation(
    service: ConversationApplicationService,
    conversation_service: AsyncMock,
    message_service: AsyncMock,
    rag_service: AsyncMock,
    conversation_id,
    user_message: Message,
    stage: str,
) -> None:
    conversation_service.list_documents.return_value = []
    message_service.create_user_message.return_value = user_message
    rag_service.answer.return_value = RAGResponse(
        answer="Answer",
        behavior="answer",
        sources=(),
    )

    if stage == "list_documents":
        conversation_service.list_documents.side_effect = asyncio.CancelledError
    elif stage == "create_user_message":
        message_service.create_user_message.side_effect = asyncio.CancelledError
    elif stage == "rag_answer":
        rag_service.answer.side_effect = asyncio.CancelledError
    else:
        message_service.create_assistant_message.side_effect = asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await service.answer(
            conversation_id=conversation_id,
            question="Question",
        )

    if stage == "list_documents":
        message_service.create_user_message.assert_not_awaited()
    elif stage == "create_user_message":
        rag_service.answer.assert_not_awaited()
    elif stage == "rag_answer":
        message_service.create_assistant_message.assert_not_awaited()
    else:
        message_service.create_assistant_message.assert_awaited_once()
