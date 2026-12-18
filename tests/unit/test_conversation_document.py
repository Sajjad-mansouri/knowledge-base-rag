import uuid

from sqlalchemy import DateTime, ForeignKey

from knowledge_base_rag.core.base import Base
from knowledge_base_rag.models.conversation_document import ConversationDocument


def test_conversation_document_is_registered_in_base_metadata() -> None:
    assert ConversationDocument.__tablename__ == "conversation_documents"
    assert ConversationDocument.__table__ in Base.metadata.tables.values()


def test_conversation_document_composite_primary_key() -> None:
    columns = ConversationDocument.__table__.c

    assert columns.conversation_id.primary_key is True
    assert columns.document_id.primary_key is True
    assert columns.conversation_id.type.python_type is uuid.UUID
    assert columns.document_id.type.python_type is uuid.UUID


def test_conversation_document_foreign_keys() -> None:
    columns = ConversationDocument.__table__.c

    for column_name, target in (
        ("conversation_id", "conversations.id"),
        ("document_id", "documents.id"),
    ):
        foreign_keys = columns[column_name].foreign_keys

        assert len(foreign_keys) == 1

        foreign_key = next(iter(foreign_keys))

        assert isinstance(foreign_key, ForeignKey)
        assert foreign_key.target_fullname == target
        assert foreign_key.ondelete == "CASCADE"


def test_conversation_document_created_at_configuration() -> None:
    column = ConversationDocument.__table__.c.created_at

    assert isinstance(column.type, DateTime)
    assert column.type.timezone is True
    assert column.nullable is False
    assert callable(column.default.arg)


def test_conversation_document_indexes() -> None:
    indexes = {
        index.name: tuple(column.name for column in index.columns)
        for index in ConversationDocument.__table__.indexes
    }

    assert indexes == {
        "ix_conversation_documents_document_id": ("document_id",),
    }
