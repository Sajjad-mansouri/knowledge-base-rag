import uuid

from sqlalchemy import DateTime, String

from knowledge_base_rag.core.base import Base
from knowledge_base_rag.models.conversation import Conversation


def test_conversation_is_registered_in_base_metadata() -> None:
    assert Conversation.__tablename__ == "conversations"
    assert Conversation.__table__ in Base.metadata.tables.values()


def test_conversation_primary_key_configuration() -> None:
    column = Conversation.__table__.c.id

    assert column.primary_key is True
    assert column.type.python_type is uuid.UUID
    assert column.default.is_callable is True


def test_conversation_columns_configuration() -> None:
    columns = Conversation.__table__.c

    assert isinstance(columns.title.type, String)
    assert columns.title.type.length == 255
    assert columns.title.nullable is True

    assert isinstance(columns.created_at.type, DateTime)
    assert columns.created_at.type.timezone is True
    assert columns.created_at.nullable is False

    assert isinstance(columns.updated_at.type, DateTime)
    assert columns.updated_at.type.timezone is True
    assert columns.updated_at.nullable is False


def test_conversation_default_values_configuration() -> None:
    columns = Conversation.__table__.c

    assert callable(columns.created_at.default.arg)
    assert callable(columns.updated_at.default.arg)
    assert callable(columns.updated_at.onupdate.arg)
