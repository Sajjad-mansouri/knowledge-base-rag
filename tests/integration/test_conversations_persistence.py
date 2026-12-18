import uuid

import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from knowledge_base_rag.models.conversation import Conversation
from knowledge_base_rag.models.conversation_document import ConversationDocument
from knowledge_base_rag.models.document import Document
from knowledge_base_rag.models.message import Message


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
