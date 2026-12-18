from dataclasses import dataclass
from uuid import UUID

from knowledge_base_rag.conversations.message_service import MessageService
from knowledge_base_rag.conversations.service import ConversationService
from knowledge_base_rag.generation.schemas import SourceReference
from knowledge_base_rag.generation.service import RAGService
from knowledge_base_rag.models.message import Message


@dataclass(frozen=True, slots=True)
class ConversationAnswer:
    message: Message
    sources: tuple[SourceReference, ...]


class ConversationApplicationService:
    """Coordinate conversation messages and RAG answer generation."""

    def __init__(
        self,
        *,
        conversation_service: ConversationService,
        message_service: MessageService,
        rag_service: RAGService,
    ) -> None:
        self._conversation_service = conversation_service
        self._message_service = message_service
        self._rag_service = rag_service

    async def answer(
        self,
        conversation_id: UUID,
        question: str,
    ) -> ConversationAnswer:
        documents = await self._conversation_service.list_documents(conversation_id)

        ready_document_ids = [
            document.id for document in documents if document.status == "ready"
        ]

        user_message = await self._message_service.create_user_message(
            conversation_id=conversation_id,
            content=question,
        )

        rag_response = await self._rag_service.answer(
            question=user_message.content,
            document_ids=ready_document_ids,
        )

        assistant_message = await self._message_service.create_assistant_message(
            conversation_id=conversation_id,
            content=rag_response.answer,
        )

        return ConversationAnswer(
            message=assistant_message,
            sources=rag_response.sources,
        )
