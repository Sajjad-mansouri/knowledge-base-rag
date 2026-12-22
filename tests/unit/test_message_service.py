import asyncio
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from knowledge_base_rag.conversations.message_service import MessageService
from knowledge_base_rag.conversations.service import ConversationNotFoundError
from knowledge_base_rag.models.conversation import Conversation
from knowledge_base_rag.models.message import Message


@pytest.fixture
def conversation() -> Conversation:
    return Conversation(
        id=uuid4(),
        title="Research",
        created_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
    )


@pytest.fixture
def session(conversation: Conversation) -> AsyncMock:
    session = AsyncMock(spec=AsyncSession)
    session.get.return_value = conversation

    result = MagicMock()
    result.all.return_value = []
    session.scalars.return_value = result

    return session


@pytest.fixture
def service(session: AsyncMock) -> MessageService:
    return MessageService(session=session)


@pytest.mark.parametrize(
    ("method_name", "role"),
    [
        ("create_user_message", "user"),
        ("create_assistant_message", "assistant"),
    ],
)
@pytest.mark.asyncio
async def test_create_message(
    service: MessageService,
    session: AsyncMock,
    conversation: Conversation,
    method_name: str,
    role: str,
) -> None:
    method = getattr(service, method_name)

    result = await method(
        conversation_id=conversation.id,
        content="  Hello, world!  ",
    )

    assert isinstance(result, Message)
    assert result.conversation_id == conversation.id
    assert result.role == role
    assert result.content == "Hello, world!"

    session.get.assert_awaited_once_with(
        Conversation,
        conversation.id,
    )
    session.add.assert_called_once_with(result)
    session.commit.assert_awaited_once()
    session.refresh.assert_awaited_once_with(result)
    session.rollback.assert_not_awaited()


@pytest.mark.parametrize(
    "method_name",
    [
        "create_user_message",
        "create_assistant_message",
    ],
)
@pytest.mark.parametrize("content", ["", " ", "   \n\t  "])
@pytest.mark.asyncio
async def test_create_message_rejects_empty_content(
    service: MessageService,
    session: AsyncMock,
    conversation: Conversation,
    method_name: str,
    content: str,
) -> None:
    method = getattr(service, method_name)

    with pytest.raises(
        ValueError,
        match="Message content must not be empty",
    ):
        await method(
            conversation_id=conversation.id,
            content=content,
        )

    session.add.assert_not_called()
    session.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_create_message_raises_when_conversation_not_found(
    service: MessageService,
    session: AsyncMock,
) -> None:
    session.get.return_value = None

    with pytest.raises(ConversationNotFoundError):
        await service.create_user_message(
            conversation_id=uuid4(),
            content="Hello",
        )

    session.add.assert_not_called()
    session.commit.assert_not_awaited()


@pytest.mark.parametrize(
    "method_name",
    [
        "create_user_message",
        "create_assistant_message",
    ],
)
@pytest.mark.asyncio
async def test_create_message_rolls_back_on_commit_failure(
    service: MessageService,
    session: AsyncMock,
    conversation: Conversation,
    method_name: str,
) -> None:
    session.commit.side_effect = RuntimeError("Database error")

    method = getattr(service, method_name)

    with pytest.raises(RuntimeError, match="Database error"):
        await method(
            conversation_id=conversation.id,
            content="Hello",
        )

    session.add.assert_called_once()
    session.commit.assert_awaited_once()
    session.rollback.assert_awaited_once()
    session.refresh.assert_not_awaited()


@pytest.mark.parametrize(
    "method_name",
    [
        "create_user_message",
        "create_assistant_message",
    ],
)
@pytest.mark.asyncio
async def test_create_message_propagates_cancellation_on_commit(
    service: MessageService,
    session: AsyncMock,
    conversation: Conversation,
    method_name: str,
) -> None:
    session.commit.side_effect = asyncio.CancelledError

    method = getattr(service, method_name)

    with pytest.raises(asyncio.CancelledError):
        await method(
            conversation_id=conversation.id,
            content="Hello",
        )

    session.rollback.assert_awaited_once()
    session.refresh.assert_not_awaited()


@pytest.mark.parametrize(
    "method_name",
    [
        "create_user_message",
        "create_assistant_message",
    ],
)
@pytest.mark.asyncio
async def test_create_message_propagates_cancellation_on_refresh(
    service: MessageService,
    session: AsyncMock,
    conversation: Conversation,
    method_name: str,
) -> None:
    session.refresh.side_effect = asyncio.CancelledError

    method = getattr(service, method_name)

    with pytest.raises(asyncio.CancelledError):
        await method(
            conversation_id=conversation.id,
            content="Hello",
        )

    session.commit.assert_awaited_once()
    session.rollback.assert_awaited_once()


@pytest.mark.parametrize(
    "method_name",
    [
        "create_user_message",
        "create_assistant_message",
    ],
)
@pytest.mark.asyncio
async def test_create_message_preserves_cancellation_when_rollback_is_cancelled(
    service: MessageService,
    session: AsyncMock,
    conversation: Conversation,
    method_name: str,
) -> None:
    session.commit.side_effect = asyncio.CancelledError
    session.rollback.side_effect = asyncio.CancelledError

    method = getattr(service, method_name)

    with pytest.raises(asyncio.CancelledError):
        await method(
            conversation_id=conversation.id,
            content="Hello",
        )

    session.rollback.assert_awaited_once()


@pytest.mark.asyncio
async def test_list_messages_returns_results(
    service: MessageService,
    session: AsyncMock,
    conversation: Conversation,
) -> None:
    messages = [
        Message(
            id=uuid4(),
            conversation_id=conversation.id,
            role="user",
            content="Question",
            created_at=datetime.now(UTC),
        ),
        Message(
            id=uuid4(),
            conversation_id=conversation.id,
            role="assistant",
            content="Answer",
            created_at=datetime.now(UTC),
        ),
    ]

    result_mock = MagicMock()
    result_mock.all.return_value = messages
    session.scalars.return_value = result_mock

    result = await service.list_messages(conversation.id)

    assert result == messages
    session.get.assert_awaited_once_with(
        Conversation,
        conversation.id,
    )
    session.scalars.assert_awaited_once()

    statement = session.scalars.await_args.args[0]
    compiled = str(statement.compile())

    assert "messages.conversation_id" in compiled
    assert "ORDER BY messages.created_at ASC" in compiled
    assert "messages.id ASC" in compiled


@pytest.mark.asyncio
async def test_list_messages_propagates_cancellation_on_query(
    service: MessageService,
    session: AsyncMock,
    conversation: Conversation,
) -> None:
    session.scalars.side_effect = asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await service.list_messages(conversation.id)

    session.scalars.assert_awaited_once()


@pytest.mark.parametrize(
    "method_name",
    [
        "create_user_message",
        "create_assistant_message",
        "list_messages",
    ],
)
@pytest.mark.asyncio
async def test_message_service_propagates_cancellation_on_conversation_lookup(
    service: MessageService,
    session: AsyncMock,
    method_name: str,
) -> None:
    session.get.side_effect = asyncio.CancelledError

    method = getattr(service, method_name)

    with pytest.raises(asyncio.CancelledError):
        if method_name == "list_messages":
            await method(uuid4())
        else:
            await method(uuid4(), "Hello")

    session.get.assert_awaited_once()
    session.add.assert_not_called()
    session.scalars.assert_not_awaited()


@pytest.mark.asyncio
async def test_list_messages_returns_empty_list(
    service: MessageService,
    session: AsyncMock,
    conversation: Conversation,
) -> None:
    result = await service.list_messages(conversation.id)

    assert result == []


@pytest.mark.asyncio
async def test_list_messages_raises_when_conversation_not_found(
    service: MessageService,
    session: AsyncMock,
) -> None:
    session.get.return_value = None

    with pytest.raises(ConversationNotFoundError):
        await service.list_messages(uuid4())

    session.scalars.assert_not_awaited()
