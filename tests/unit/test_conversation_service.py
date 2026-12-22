import asyncio
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID, uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from knowledge_base_rag.conversations.service import (
    ConversationDocumentNotFoundError,
    ConversationNotFoundError,
    ConversationService,
    DocumentNotFoundError,
)
from knowledge_base_rag.models.conversation import Conversation
from knowledge_base_rag.models.conversation_document import ConversationDocument
from knowledge_base_rag.models.document import Document


@pytest.fixture
def conversation() -> Conversation:
    return Conversation(
        id=uuid4(),
        title="Research",
        created_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
    )


@pytest.fixture
def document() -> Document:
    return Document(
        id=uuid4(),
        filename="architecture.pdf",
        storage_path=f"documents/{uuid4()}.pdf",
        file_type="pdf",
        file_size=1024,
        checksum="a" * 64,
        status="uploaded",
        created_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
    )


@pytest.fixture
def session(
    conversation: Conversation,
    document: Document,
) -> AsyncMock:
    session = AsyncMock(spec=AsyncSession)

    async def get_model(model: type, object_id: UUID):
        if model is Conversation and object_id == conversation.id:
            return conversation
        if model is Document and object_id == document.id:
            return document
        return None

    session.get.side_effect = get_model

    result = MagicMock()
    result.all.return_value = [conversation]
    session.scalars.return_value = result

    return session


@pytest.fixture
def service(session: AsyncMock) -> ConversationService:
    return ConversationService(session=session)


@pytest.mark.asyncio
async def test_create_conversation_with_title(
    service: ConversationService,
    session: AsyncMock,
) -> None:
    result = await service.create_conversation(title="Research")

    assert result.title == "Research"
    session.add.assert_called_once_with(result)
    session.commit.assert_awaited_once()
    session.refresh.assert_awaited_once_with(result)


@pytest.mark.asyncio
async def test_create_conversation_without_title(
    service: ConversationService,
    session: AsyncMock,
) -> None:
    result = await service.create_conversation()

    assert result.title is None
    session.add.assert_called_once_with(result)
    session.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_create_conversation_rolls_back_on_commit_failure(
    service: ConversationService,
    session: AsyncMock,
) -> None:
    session.commit.side_effect = RuntimeError("Database error")

    with pytest.raises(RuntimeError, match="Database error"):
        await service.create_conversation(title="Research")

    session.rollback.assert_awaited_once()
    session.refresh.assert_not_awaited()


@pytest.mark.asyncio
async def test_create_conversation_propagates_cancellation_on_commit(
    service: ConversationService,
    session: AsyncMock,
) -> None:
    session.commit.side_effect = asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await service.create_conversation(title="Research")

    session.rollback.assert_awaited_once()
    session.refresh.assert_not_awaited()


@pytest.mark.asyncio
async def test_create_conversation_preserves_cancellation_when_rollback_is_cancelled(
    service: ConversationService,
    session: AsyncMock,
) -> None:
    session.commit.side_effect = asyncio.CancelledError
    session.rollback.side_effect = asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await service.create_conversation(title="Research")

    session.rollback.assert_awaited_once()


@pytest.mark.asyncio
async def test_create_conversation_propagates_cancellation_on_refresh(
    service: ConversationService,
    session: AsyncMock,
) -> None:
    session.refresh.side_effect = asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await service.create_conversation(title="Research")

    session.commit.assert_awaited_once()
    session.rollback.assert_awaited_once()


@pytest.mark.asyncio
async def test_list_conversations_returns_results(
    service: ConversationService,
    session: AsyncMock,
    conversation: Conversation,
) -> None:
    result = await service.list_conversations()

    assert result == [conversation]
    session.scalars.assert_awaited_once()

    statement = session.scalars.await_args.args[0]
    compiled = str(statement.compile())

    assert "ORDER BY conversations.updated_at DESC" in compiled
    assert "conversations.id DESC" in compiled
    assert statement._limit_clause.value == 20
    assert statement._offset_clause.value == 0


@pytest.mark.asyncio
async def test_list_conversations_propagates_cancellation(
    service: ConversationService,
    session: AsyncMock,
) -> None:
    session.scalars.side_effect = asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await service.list_conversations()

    session.scalars.assert_awaited_once()


@pytest.mark.asyncio
async def test_list_conversations_accepts_custom_pagination(
    service: ConversationService,
    session: AsyncMock,
) -> None:
    await service.list_conversations(limit=10, offset=20)

    statement = session.scalars.await_args.args[0]

    assert statement._limit_clause.value == 10
    assert statement._offset_clause.value == 20


@pytest.mark.parametrize(
    "limit",
    [0, -1, 101],
)
@pytest.mark.asyncio
async def test_list_conversations_rejects_invalid_limit(
    service: ConversationService,
    session: AsyncMock,
    limit: int,
) -> None:
    with pytest.raises(ValueError, match="Limit must be between"):
        await service.list_conversations(limit=limit)

    session.scalars.assert_not_awaited()


@pytest.mark.parametrize(
    "offset",
    [-1, -10],
)
@pytest.mark.asyncio
async def test_list_conversations_rejects_negative_offset(
    service: ConversationService,
    session: AsyncMock,
    offset: int,
) -> None:
    with pytest.raises(ValueError, match="Offset cannot be negative"):
        await service.list_conversations(offset=offset)

    session.scalars.assert_not_awaited()


@pytest.mark.asyncio
async def test_get_conversation_returns_existing_conversation(
    service: ConversationService,
    session: AsyncMock,
    conversation: Conversation,
) -> None:
    result = await service.get_conversation(conversation.id)

    assert result is conversation
    session.get.assert_awaited_once_with(
        Conversation,
        conversation.id,
    )


@pytest.mark.asyncio
async def test_get_conversation_raises_when_not_found(
    service: ConversationService,
    session: AsyncMock,
) -> None:
    session.get.return_value = None

    with pytest.raises(ConversationNotFoundError):
        await service.get_conversation(uuid4())


@pytest.mark.asyncio
async def test_update_conversation_changes_title(
    service: ConversationService,
    session: AsyncMock,
    conversation: Conversation,
) -> None:
    result = await service.update_conversation(
        conversation_id=conversation.id,
        title="Updated research",
    )

    assert result is conversation
    assert conversation.title == "Updated research"
    session.commit.assert_awaited_once()
    session.refresh.assert_awaited_once_with(conversation)


@pytest.mark.asyncio
async def test_update_conversation_rolls_back_on_commit_failure(
    service: ConversationService,
    session: AsyncMock,
    conversation: Conversation,
) -> None:
    session.commit.side_effect = RuntimeError("Database error")

    with pytest.raises(RuntimeError, match="Database error"):
        await service.update_conversation(
            conversation_id=conversation.id,
            title="Updated research",
        )

    session.rollback.assert_awaited_once()
    session.refresh.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["commit", "refresh"])
async def test_update_conversation_propagates_cancellation(
    service: ConversationService,
    session: AsyncMock,
    conversation: Conversation,
    stage: str,
) -> None:
    if stage == "commit":
        session.commit.side_effect = asyncio.CancelledError
    else:
        session.refresh.side_effect = asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await service.update_conversation(
            conversation_id=conversation.id,
            title="Updated research",
        )

    if stage == "commit":
        session.refresh.assert_not_awaited()
    else:
        session.refresh.assert_awaited_once_with(conversation)

    session.rollback.assert_awaited_once()


@pytest.mark.asyncio
async def test_update_conversation_preserves_cancellation_when_rollback_is_cancelled(
    service: ConversationService,
    session: AsyncMock,
    conversation: Conversation,
) -> None:
    session.commit.side_effect = asyncio.CancelledError
    session.rollback.side_effect = asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await service.update_conversation(
            conversation_id=conversation.id,
            title="Updated research",
        )

    session.rollback.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["get", "scalars"])
async def test_list_documents_propagates_cancellation(
    service: ConversationService,
    session: AsyncMock,
    conversation: Conversation,
    stage: str,
) -> None:
    if stage == "get":
        session.get.side_effect = asyncio.CancelledError
    else:
        session.scalars.side_effect = asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await service.list_documents(conversation.id)

    if stage == "get":
        session.scalars.assert_not_awaited()
    else:
        session.scalars.assert_awaited_once()


@pytest.mark.asyncio
async def test_get_conversation_propagates_cancellation(
    service: ConversationService,
    session: AsyncMock,
) -> None:
    session.get.side_effect = asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await service.get_conversation(uuid4())

    session.get.assert_awaited_once()


@pytest.mark.asyncio
async def test_attach_document_successfully(
    service: ConversationService,
    session: AsyncMock,
    conversation: Conversation,
    document: Document,
) -> None:
    result_mock = MagicMock()
    result_mock.rowcount = 1
    session.execute.return_value = result_mock

    result = await service.attach_document(
        conversation_id=conversation.id,
        document_id=document.id,
    )

    session.get.assert_any_await(Conversation, conversation.id)
    session.get.assert_any_await(Document, document.id)
    session.execute.assert_awaited_once()
    session.commit.assert_awaited_once()
    session.rollback.assert_not_awaited()

    statement = session.execute.await_args.args[0]
    compiled = str(statement.compile())

    assert "ON CONFLICT" in compiled
    assert "DO NOTHING" in compiled
    assert result.document is document
    assert result.created is True


@pytest.mark.asyncio
async def test_attach_document_raises_when_conversation_not_found(
    service: ConversationService,
    session: AsyncMock,
    document: Document,
) -> None:
    session.get.side_effect = [None]

    with pytest.raises(ConversationNotFoundError):
        await service.attach_document(
            conversation_id=uuid4(),
            document_id=document.id,
        )

    session.execute.assert_not_awaited()
    session.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_attach_document_raises_when_document_not_found(
    service: ConversationService,
    session: AsyncMock,
    conversation: Conversation,
) -> None:
    session.get.side_effect = [conversation, None]

    with pytest.raises(DocumentNotFoundError):
        await service.attach_document(
            conversation_id=conversation.id,
            document_id=uuid4(),
        )

    session.execute.assert_not_awaited()
    session.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_attach_document_rolls_back_on_database_error(
    service: ConversationService,
    session: AsyncMock,
    conversation: Conversation,
    document: Document,
) -> None:
    session.execute.side_effect = RuntimeError("Database error")

    with pytest.raises(RuntimeError, match="Database error"):
        await service.attach_document(
            conversation_id=conversation.id,
            document_id=document.id,
        )

    session.rollback.assert_awaited_once()
    session.commit.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["execute", "commit"])
async def test_attach_document_propagates_cancellation(
    service: ConversationService,
    session: AsyncMock,
    conversation: Conversation,
    document: Document,
    stage: str,
) -> None:
    if stage == "execute":
        session.execute.side_effect = asyncio.CancelledError
    else:
        session.commit.side_effect = asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await service.attach_document(
            conversation_id=conversation.id,
            document_id=document.id,
        )

    if stage == "execute":
        session.commit.assert_not_awaited()
    else:
        session.commit.assert_awaited_once()

    session.rollback.assert_awaited_once()


@pytest.mark.asyncio
async def test_attach_document_preserves_cancellation_when_rollback_is_cancelled(
    service: ConversationService,
    session: AsyncMock,
    conversation: Conversation,
    document: Document,
) -> None:
    session.commit.side_effect = asyncio.CancelledError
    session.rollback.side_effect = asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await service.attach_document(
            conversation_id=conversation.id,
            document_id=document.id,
        )

    session.rollback.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["delete", "commit"])
async def test_detach_document_propagates_cancellation(
    service: ConversationService,
    session: AsyncMock,
    conversation: Conversation,
    stage: str,
) -> None:
    association = ConversationDocument(
        conversation_id=conversation.id,
        document_id=uuid4(),
        created_at=datetime.now(UTC),
    )
    session.scalar.return_value = association

    if stage == "delete":
        session.delete.side_effect = asyncio.CancelledError
    else:
        session.commit.side_effect = asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await service.detach_document(
            conversation.id,
            association.document_id,
        )

    if stage == "delete":
        session.commit.assert_not_awaited()
    else:
        session.commit.assert_awaited_once()

    session.rollback.assert_awaited_once()


@pytest.mark.asyncio
async def test_detach_document_preserves_cancellation_when_rollback_is_cancelled(
    service: ConversationService,
    session: AsyncMock,
    conversation: Conversation,
) -> None:
    association = ConversationDocument(
        conversation_id=conversation.id,
        document_id=uuid4(),
        created_at=datetime.now(UTC),
    )
    session.scalar.return_value = association
    session.commit.side_effect = asyncio.CancelledError
    session.rollback.side_effect = asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await service.detach_document(
            conversation.id,
            association.document_id,
        )

    session.rollback.assert_awaited_once()


@pytest.mark.asyncio
async def test_attach_document_returns_existing_result(
    service: ConversationService,
    session: AsyncMock,
    conversation: Conversation,
    document: Document,
) -> None:
    result_mock = MagicMock()
    result_mock.rowcount = 0
    session.execute.return_value = result_mock

    result = await service.attach_document(
        conversation_id=conversation.id,
        document_id=document.id,
    )

    assert result.document is document
    assert result.created is False
    session.commit.assert_awaited_once()
    session.rollback.assert_not_awaited()


@pytest.mark.asyncio
async def test_list_documents_returns_attached_documents(
    service: ConversationService,
    session: AsyncMock,
    conversation: Conversation,
    document: Document,
) -> None:
    result_mock = MagicMock()
    result_mock.all.return_value = [document]
    session.scalars.return_value = result_mock

    result = await service.list_documents(conversation.id)

    assert result == [document]
    session.get.assert_awaited_once_with(
        Conversation,
        conversation.id,
    )
    session.scalars.assert_awaited_once()

    statement = session.scalars.await_args.args[0]
    compiled = str(statement.compile())

    assert "JOIN conversation_documents" in compiled
    assert "conversation_documents.conversation_id" in compiled
    assert "ORDER BY conversation_documents.created_at ASC" in compiled
    assert "documents.id ASC" in compiled


@pytest.mark.asyncio
async def test_list_documents_raises_when_conversation_not_found(
    service: ConversationService,
    session: AsyncMock,
) -> None:
    session.get.return_value = None

    with pytest.raises(ConversationNotFoundError):
        await service.list_documents(uuid4())

    session.scalars.assert_not_awaited()


@pytest.mark.asyncio
async def test_detach_document_removes_association(
    service: ConversationService,
    session: AsyncMock,
    conversation: Conversation,
    document: Document,
) -> None:
    association = ConversationDocument(
        conversation_id=conversation.id,
        document_id=document.id,
        created_at=datetime.now(UTC),
    )
    session.scalar.return_value = association

    result = await service.detach_document(
        conversation.id,
        document.id,
    )

    assert result is None
    session.get.assert_awaited_once_with(
        Conversation,
        conversation.id,
    )
    session.scalar.assert_awaited_once()
    session.delete.assert_awaited_once_with(association)
    session.commit.assert_awaited_once()
    session.rollback.assert_not_awaited()

    statement = session.scalar.await_args.args[0]
    compiled = str(statement.compile())

    assert "conversation_documents.conversation_id" in compiled
    assert "conversation_documents.document_id" in compiled


@pytest.mark.asyncio
async def test_detach_document_raises_when_association_not_found(
    service: ConversationService,
    session: AsyncMock,
    conversation: Conversation,
    document: Document,
) -> None:
    session.scalar.return_value = None

    with pytest.raises(ConversationDocumentNotFoundError):
        await service.detach_document(
            conversation.id,
            document.id,
        )

    session.get.assert_awaited_once_with(
        Conversation,
        conversation.id,
    )
    session.scalar.assert_awaited_once()
    session.delete.assert_not_awaited()
    session.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_detach_document_raises_when_conversation_not_found(
    service: ConversationService,
    session: AsyncMock,
) -> None:
    session.get.return_value = None

    with pytest.raises(ConversationNotFoundError):
        await service.detach_document(
            uuid4(),
            uuid4(),
        )

    session.scalar.assert_not_awaited()
    session.delete.assert_not_awaited()
    session.commit.assert_not_awaited()
