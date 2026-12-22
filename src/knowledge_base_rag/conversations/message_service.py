import asyncio
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from knowledge_base_rag.conversations.service import (
    ConversationNotFoundError,
)
from knowledge_base_rag.models.conversation import Conversation
from knowledge_base_rag.models.message import Message


class MessageService:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create_user_message(
        self,
        conversation_id: UUID,
        content: str,
    ) -> Message:
        return await self._create_message(
            conversation_id=conversation_id,
            role="user",
            content=content,
        )

    async def create_assistant_message(
        self,
        conversation_id: UUID,
        content: str,
    ) -> Message:
        return await self._create_message(
            conversation_id=conversation_id,
            role="assistant",
            content=content,
        )

    async def _create_message(
        self,
        conversation_id: UUID,
        role: str,
        content: str,
    ) -> Message:
        conversation = await self.session.get(
            Conversation,
            conversation_id,
        )

        if conversation is None:
            raise ConversationNotFoundError

        normalized_content = content.strip()

        if not normalized_content:
            raise ValueError("Message content must not be empty.")

        message = Message(
            conversation_id=conversation_id,
            role=role,
            content=normalized_content,
        )

        try:
            self.session.add(message)
            await self.session.commit()
            await self.session.refresh(message)
        except asyncio.CancelledError:
            try:
                await self.session.rollback()
            except asyncio.CancelledError:
                pass
            except Exception:
                pass
            raise
        except Exception:
            await self.session.rollback()
            raise

        return message

    async def list_messages(
        self,
        conversation_id: UUID,
    ) -> list[Message]:
        conversation = await self.session.get(
            Conversation,
            conversation_id,
        )

        if conversation is None:
            raise ConversationNotFoundError

        statement = (
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(
                Message.created_at.asc(),
                Message.id.asc(),
            )
        )

        result = await self.session.scalars(statement)
        return list(result.all())
