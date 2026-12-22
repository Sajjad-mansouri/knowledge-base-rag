import uuid
from datetime import UTC, datetime

import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from knowledge_base_rag.conversations.application_service import (
    ConversationApplicationService,
)
from knowledge_base_rag.conversations.message_service import MessageService
from knowledge_base_rag.conversations.service import ConversationService
from knowledge_base_rag.generation.context import ContextBuilder
from knowledge_base_rag.generation.schemas import GenerationResult
from knowledge_base_rag.generation.service import RAGService
from knowledge_base_rag.models.chunk import Chunk
from knowledge_base_rag.models.conversation import Conversation
from knowledge_base_rag.models.conversation_document import ConversationDocument
from knowledge_base_rag.models.document import Document
from knowledge_base_rag.models.message import Message
from knowledge_base_rag.retrieval.repository import (
    SQLAlchemyRetrievalRepository,
)
from knowledge_base_rag.retrieval.service import RetrievalService


@pytest.mark.asyncio
async def test_conversation_persistence(
    db_session: AsyncSession,
) -> None:
    conversation = Conversation(title="Architecture Discussion")

    db_session.add(conversation)
    await db_session.flush()

    result = await db_session.execute(
        select(Conversation).where(Conversation.id == conversation.id)
    )
    persisted_conversation = result.scalar_one()

    assert persisted_conversation.id == conversation.id
    assert persisted_conversation.title == "Architecture Discussion"
    assert persisted_conversation.created_at is not None
    assert persisted_conversation.updated_at is not None


@pytest.mark.asyncio
async def test_conversation_can_be_created_without_title(
    db_session: AsyncSession,
) -> None:
    conversation = Conversation()

    db_session.add(conversation)
    await db_session.flush()

    result = await db_session.execute(
        select(Conversation).where(Conversation.id == conversation.id)
    )
    persisted_conversation = result.scalar_one()

    assert persisted_conversation.id is not None
    assert persisted_conversation.title is None
    assert isinstance(persisted_conversation.id, uuid.UUID)


@pytest.mark.asyncio
async def test_conversation_document_persistence(
    db_session: AsyncSession,
) -> None:
    document = Document(
        filename="architecture.pdf",
        storage_path=f"documents/{uuid.uuid4()}.pdf",
        file_type="pdf",
        file_size=1024,
        checksum="b" * 64,
    )
    conversation = Conversation(title="Architecture Discussion")

    db_session.add_all([document, conversation])
    await db_session.flush()

    association = ConversationDocument(
        conversation_id=conversation.id,
        document_id=document.id,
    )
    db_session.add(association)
    await db_session.flush()

    result = await db_session.execute(
        select(ConversationDocument).where(
            ConversationDocument.conversation_id == conversation.id,
            ConversationDocument.document_id == document.id,
        )
    )
    persisted_association = result.scalar_one()

    assert persisted_association.conversation_id == conversation.id
    assert persisted_association.document_id == document.id
    assert persisted_association.created_at is not None


@pytest.mark.asyncio
async def test_duplicate_conversation_document_is_rejected(
    db_session: AsyncSession,
) -> None:
    document = Document(
        filename="architecture.pdf",
        storage_path=f"documents/{uuid.uuid4()}.pdf",
        file_type="pdf",
        file_size=1024,
        checksum="c" * 64,
    )
    conversation = Conversation(title="Architecture Discussion")

    db_session.add_all([document, conversation])
    await db_session.flush()

    association = ConversationDocument(
        conversation_id=conversation.id,
        document_id=document.id,
    )
    db_session.add(association)
    await db_session.flush()
    db_session.expunge(association)
    duplicate = ConversationDocument(
        conversation_id=conversation.id,
        document_id=document.id,
    )
    db_session.add(duplicate)

    with pytest.raises(IntegrityError):
        await db_session.flush()

    await db_session.rollback()


@pytest.mark.asyncio
async def test_deleting_conversation_cascades_to_associations_and_messages(
    db_session: AsyncSession,
) -> None:
    document = Document(
        filename="architecture.pdf",
        storage_path=f"documents/{uuid.uuid4()}.pdf",
        file_type="pdf",
        file_size=1024,
        checksum="d" * 64,
    )
    conversation = Conversation(title="Architecture Discussion")

    db_session.add_all([document, conversation])
    await db_session.flush()

    association = ConversationDocument(
        conversation_id=conversation.id,
        document_id=document.id,
    )
    message = Message(
        conversation_id=conversation.id,
        role="user",
        content="Explain the architecture.",
    )

    db_session.add_all([association, message])
    await db_session.flush()

    conversation_id = conversation.id
    document_id = document.id
    message_id = message.id

    await db_session.delete(conversation)
    await db_session.flush()

    association_result = await db_session.execute(
        select(ConversationDocument).where(
            ConversationDocument.conversation_id == conversation_id
        )
    )
    message_result = await db_session.execute(
        select(Message).where(Message.id == message_id)
    )
    document_result = await db_session.execute(
        select(Document).where(Document.id == document_id)
    )

    assert association_result.scalars().all() == []
    assert message_result.scalar_one_or_none() is None
    assert document_result.scalar_one_or_none() is not None


@pytest.mark.asyncio
async def test_deleting_document_cascades_to_conversation_associations(
    db_session: AsyncSession,
) -> None:
    document = Document(
        filename="architecture.pdf",
        storage_path=f"documents/{uuid.uuid4()}.pdf",
        file_type="pdf",
        file_size=1024,
        checksum="e" * 64,
    )
    conversation = Conversation(title="Architecture Discussion")

    db_session.add_all([document, conversation])
    await db_session.flush()

    association = ConversationDocument(
        conversation_id=conversation.id,
        document_id=document.id,
    )
    message = Message(
        conversation_id=conversation.id,
        role="user",
        content="Explain the architecture.",
    )

    db_session.add_all([association, message])
    await db_session.flush()

    document_id = document.id
    conversation_id = conversation.id
    message_id = message.id

    await db_session.delete(document)
    await db_session.flush()

    association_result = await db_session.execute(
        select(ConversationDocument).where(
            ConversationDocument.document_id == document_id
        )
    )
    conversation_result = await db_session.execute(
        select(Conversation).where(Conversation.id == conversation_id)
    )
    message_result = await db_session.execute(
        select(Message).where(Message.id == message_id)
    )

    assert association_result.scalars().all() == []
    assert conversation_result.scalar_one_or_none() is not None
    assert message_result.scalar_one_or_none() is not None


@pytest.mark.asyncio
async def test_invalid_message_role_is_rejected(
    db_session: AsyncSession,
) -> None:
    conversation = Conversation(title="Architecture Discussion")
    db_session.add(conversation)
    await db_session.flush()

    message = Message(
        conversation_id=conversation.id,
        role="system",
        content="Invalid role.",
    )
    db_session.add(message)

    with pytest.raises(IntegrityError):
        await db_session.flush()

    await db_session.rollback()


@pytest.mark.asyncio
async def test_attach_document_is_idempotent(
    db_session: AsyncSession,
) -> None:
    from knowledge_base_rag.conversations.service import ConversationService

    document = Document(
        filename="architecture.pdf",
        storage_path=f"documents/{uuid.uuid4()}.pdf",
        file_type="pdf",
        file_size=1024,
        checksum="f" * 64,
        status="uploaded",
    )
    conversation = Conversation(title="Architecture Discussion")

    db_session.add_all([document, conversation])
    await db_session.flush()

    service = ConversationService(session=db_session)

    first_result = await service.attach_document(
        conversation_id=conversation.id,
        document_id=document.id,
    )
    second_result = await service.attach_document(
        conversation_id=conversation.id,
        document_id=document.id,
    )

    assert first_result.document.id == document.id
    assert first_result.created is True

    assert second_result.document.id == document.id
    assert second_result.created is False

    result = await db_session.execute(
        select(ConversationDocument).where(
            ConversationDocument.conversation_id == conversation.id,
            ConversationDocument.document_id == document.id,
        )
    )

    assert len(result.scalars().all()) == 1


@pytest.mark.asyncio
async def test_list_conversation_documents_returns_only_attached_documents(
    db_session: AsyncSession,
) -> None:
    from knowledge_base_rag.conversations.service import ConversationService

    first_document = Document(
        filename="first.pdf",
        storage_path=f"documents/{uuid.uuid4()}.pdf",
        file_type="pdf",
        file_size=1024,
        checksum="1" * 64,
    )
    second_document = Document(
        filename="second.docx",
        storage_path=f"documents/{uuid.uuid4()}.docx",
        file_type="docx",
        file_size=2048,
        checksum="2" * 64,
    )
    unrelated_document = Document(
        filename="unrelated.pdf",
        storage_path=f"documents/{uuid.uuid4()}.pdf",
        file_type="pdf",
        file_size=512,
        checksum="3" * 64,
    )

    conversation = Conversation(title="Research")
    another_conversation = Conversation(title="Other research")

    db_session.add_all(
        [
            first_document,
            second_document,
            unrelated_document,
            conversation,
            another_conversation,
        ]
    )
    await db_session.flush()

    db_session.add_all(
        [
            ConversationDocument(
                conversation_id=conversation.id,
                document_id=first_document.id,
            ),
            ConversationDocument(
                conversation_id=conversation.id,
                document_id=second_document.id,
            ),
            ConversationDocument(
                conversation_id=another_conversation.id,
                document_id=unrelated_document.id,
            ),
        ]
    )
    await db_session.flush()

    service = ConversationService(session=db_session)

    result = await service.list_documents(conversation.id)

    assert {document.id for document in result} == {
        first_document.id,
        second_document.id,
    }
    assert len(result) == 2
    assert {document.filename for document in result} == {
        "first.pdf",
        "second.docx",
    }


@pytest.mark.asyncio
async def test_detach_document_removes_only_conversation_association(
    db_session: AsyncSession,
) -> None:
    from knowledge_base_rag.conversations.service import ConversationService

    document = Document(
        filename="architecture.pdf",
        storage_path=f"documents/{uuid.uuid4()}.pdf",
        file_type="pdf",
        file_size=1024,
        checksum="a" * 64,
    )
    conversation = Conversation(title="Research")
    another_conversation = Conversation(title="Other research")

    db_session.add_all([document, conversation, another_conversation])
    await db_session.flush()

    db_session.add_all(
        [
            ConversationDocument(
                conversation_id=conversation.id,
                document_id=document.id,
            ),
            ConversationDocument(
                conversation_id=another_conversation.id,
                document_id=document.id,
            ),
        ]
    )
    await db_session.flush()

    service = ConversationService(session=db_session)

    await service.detach_document(
        conversation_id=conversation.id,
        document_id=document.id,
    )

    remaining_associations = await db_session.scalars(
        select(ConversationDocument).where(
            ConversationDocument.document_id == document.id,
        )
    )
    remaining_document = await db_session.get(Document, document.id)

    assert remaining_document is not None
    assert remaining_document.filename == "architecture.pdf"
    assert [
        association.conversation_id for association in remaining_associations.all()
    ] == [another_conversation.id]


class FakeEmbeddingProvider:
    async def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        raise NotImplementedError

    async def embed_query(self, text: str) -> list[float]:
        return [1.0] + [0.0] * 1535


class FakeGenerationProvider:
    def __init__(self) -> None:
        self.prompt = ""

    async def generate(
        self,
        *,
        system_instruction: str,
        prompt: str,
    ) -> GenerationResult:
        self.prompt = prompt
        return GenerationResult(
            answer="Answer based on the conversation documents.",
            behavior="answer",
        )


class FakeGenerationTokenCounter:
    async def count_tokens(
        self,
        *,
        system_instruction: str,
        prompt: str,
    ) -> int:
        return len(prompt.split())


@pytest.mark.asyncio
async def test_conversation_answer_retrieves_only_attached_ready_documents(
    db_session: AsyncSession,
) -> None:
    conversation = Conversation(title="First conversation")
    another_conversation = Conversation(title="Second conversation")

    allowed_document = Document(
        filename="allowed.pdf",
        storage_path=f"documents/{uuid.uuid4()}.pdf",
        file_type="pdf",
        file_size=1024,
        checksum=uuid.uuid4().hex + uuid.uuid4().hex,
        status="ready",
    )
    other_document = Document(
        filename="other.pdf",
        storage_path=f"documents/{uuid.uuid4()}.pdf",
        file_type="pdf",
        file_size=1024,
        checksum=uuid.uuid4().hex + uuid.uuid4().hex,
        status="ready",
    )
    unattached_document = Document(
        filename="unattached.pdf",
        storage_path=f"documents/{uuid.uuid4()}.pdf",
        file_type="pdf",
        file_size=1024,
        checksum=uuid.uuid4().hex + uuid.uuid4().hex,
        status="ready",
    )
    processing_document = Document(
        filename="processing.pdf",
        storage_path=f"documents/{uuid.uuid4()}.pdf",
        file_type="pdf",
        file_size=1024,
        checksum=uuid.uuid4().hex + uuid.uuid4().hex,
        status="processing",
    )

    db_session.add_all(
        [
            conversation,
            another_conversation,
            allowed_document,
            other_document,
            unattached_document,
            processing_document,
        ]
    )
    await db_session.flush()

    db_session.add_all(
        [
            ConversationDocument(
                conversation_id=conversation.id,
                document_id=allowed_document.id,
            ),
            ConversationDocument(
                conversation_id=conversation.id,
                document_id=processing_document.id,
            ),
            ConversationDocument(
                conversation_id=another_conversation.id,
                document_id=other_document.id,
            ),
        ]
    )

    def embedding(first: float) -> list[float]:
        return [first] + [0.0] * 1535

    db_session.add_all(
        [
            Chunk(
                document_id=allowed_document.id,
                content="Allowed source content.",
                chunk_index=0,
                page_number=1,
                token_count=3,
                embedding=embedding(1.0),
            ),
            Chunk(
                document_id=other_document.id,
                content="Other conversation content.",
                chunk_index=0,
                page_number=1,
                token_count=3,
                embedding=embedding(1.0),
            ),
            Chunk(
                document_id=unattached_document.id,
                content="Unattached document content.",
                chunk_index=0,
                page_number=1,
                token_count=3,
                embedding=embedding(1.0),
            ),
            Chunk(
                document_id=processing_document.id,
                content="Processing document content.",
                chunk_index=0,
                page_number=1,
                token_count=3,
                embedding=embedding(1.0),
            ),
        ]
    )
    await db_session.flush()

    embedding_provider = FakeEmbeddingProvider()
    generation_provider = FakeGenerationProvider()

    retrieval_service = RetrievalService(
        embedding_provider=embedding_provider,
        repository=SQLAlchemyRetrievalRepository(db_session),
    )
    rag_service = RAGService(
        retrieval_service=retrieval_service,
        context_builder=ContextBuilder(
            token_counter=FakeGenerationTokenCounter(),
            max_context_tokens=8000,
        ),
        generation_provider=generation_provider,
    )
    application_service = ConversationApplicationService(
        conversation_service=ConversationService(db_session),
        message_service=MessageService(db_session),
        rag_service=rag_service,
    )

    result = await application_service.answer(
        conversation_id=conversation.id,
        question="What does the allowed document explain?",
    )

    assert result.message.content == ("Answer based on the conversation documents.")
    assert len(result.sources) == 1
    assert result.sources[0].document_id == allowed_document.id
    assert result.sources[0].filename == "allowed.pdf"

    assert "Allowed source content." in generation_provider.prompt
    assert "Other conversation content." not in generation_provider.prompt
    assert "Unattached document content." not in generation_provider.prompt
    assert "Processing document content." not in generation_provider.prompt


@pytest.mark.asyncio
async def test_message_with_nonexistent_conversation_is_rejected(
    db_session: AsyncSession,
) -> None:
    message = Message(
        conversation_id=uuid.uuid4(),
        role="user",
        content="This message references a nonexistent conversation.",
    )
    db_session.add(message)

    with pytest.raises(IntegrityError):
        await db_session.flush()

    await db_session.rollback()


@pytest.mark.asyncio
async def test_updating_conversation_title_updates_timestamp(
    db_session: AsyncSession,
) -> None:

    conversation = Conversation(
        title="Original title",
        updated_at=datetime(2000, 1, 1, tzinfo=UTC),
    )
    db_session.add(conversation)
    await db_session.flush()

    service = ConversationService(session=db_session)

    result = await service.update_conversation(
        conversation_id=conversation.id,
        title="Updated title",
    )

    assert result.title == "Updated title"
    assert result.updated_at > datetime(2000, 1, 1, tzinfo=UTC)
