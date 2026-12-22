import asyncio
from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from knowledge_base_rag.models.conversation import Conversation
from knowledge_base_rag.models.conversation_document import ConversationDocument
from knowledge_base_rag.models.document import Document


@dataclass(frozen=True, slots=True)
class AttachDocumentResult:
    document: Document
    created: bool


class ConversationNotFoundError(Exception):
    pass


class DocumentNotFoundError(Exception):
    pass


class ConversationDocumentNotFoundError(Exception):
    pass


class ConversationService:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create_conversation(
        self,
        title: str | None = None,
    ) -> Conversation:
        conversation = Conversation(title=title)

        try:
            self.session.add(conversation)
            await self.session.commit()
            await self.session.refresh(conversation)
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

        return conversation

    async def list_conversations(
        self,
        limit: int = 20,
        offset: int = 0,
    ) -> list[Conversation]:
        if not 1 <= limit <= 100:
            raise ValueError("Limit must be between 1 and 100.")

        if offset < 0:
            raise ValueError("Offset cannot be negative.")

        statement = (
            select(Conversation)
            .order_by(
                Conversation.updated_at.desc(),
                Conversation.id.desc(),
            )
            .limit(limit)
            .offset(offset)
        )

        result = await self.session.scalars(statement)
        return list(result.all())

    async def get_conversation(
        self,
        conversation_id: UUID,
    ) -> Conversation:
        conversation = await self.session.get(
            Conversation,
            conversation_id,
        )

        if conversation is None:
            raise ConversationNotFoundError

        return conversation

    async def attach_document(
        self,
        conversation_id: UUID,
        document_id: UUID,
    ) -> AttachDocumentResult:
        await self.get_conversation(conversation_id)

        document = await self.session.get(Document, document_id)
        if document is None:
            raise DocumentNotFoundError

        statement = (
            insert(ConversationDocument)
            .values(
                conversation_id=conversation_id,
                document_id=document_id,
            )
            .on_conflict_do_nothing(
                index_elements=[
                    ConversationDocument.conversation_id,
                    ConversationDocument.document_id,
                ],
            )
        )

        try:
            result = await self.session.execute(statement)
            await self.session.commit()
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

        return AttachDocumentResult(
            document=document,
            created=result.rowcount == 1,
        )

    async def list_documents(
        self,
        conversation_id: UUID,
    ) -> list[Document]:
        await self.get_conversation(conversation_id)

        statement = (
            select(Document)
            .join(
                ConversationDocument,
                ConversationDocument.document_id == Document.id,
            )
            .where(
                ConversationDocument.conversation_id == conversation_id,
            )
            .order_by(
                ConversationDocument.created_at.asc(),
                Document.id.asc(),
            )
        )

        result = await self.session.scalars(statement)
        return list(result.all())

    async def detach_document(
        self,
        conversation_id: UUID,
        document_id: UUID,
    ) -> None:
        await self.get_conversation(conversation_id)

        statement = select(ConversationDocument).where(
            ConversationDocument.conversation_id == conversation_id,
            ConversationDocument.document_id == document_id,
        )

        association = await self.session.scalar(statement)

        if association is None:
            raise ConversationDocumentNotFoundError

        try:
            await self.session.delete(association)
            await self.session.commit()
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

    async def update_conversation(
        self,
        conversation_id: UUID,
        title: str | None,
    ) -> Conversation:
        conversation = await self.get_conversation(conversation_id)
        conversation.title = title

        try:
            await self.session.commit()
            await self.session.refresh(conversation)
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
        return conversation
