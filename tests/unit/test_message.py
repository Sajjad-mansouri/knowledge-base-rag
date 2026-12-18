import uuid

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, String, Text

from knowledge_base_rag.core.base import Base
from knowledge_base_rag.models.message import Message


def test_message_is_registered_in_base_metadata() -> None:
    assert Message.__tablename__ == "messages"
    assert Message.__table__ in Base.metadata.tables.values()


def test_message_primary_key_configuration() -> None:
    column = Message.__table__.c.id

    assert column.primary_key is True
    assert column.type.python_type is uuid.UUID
    assert column.default.is_callable is True


def test_message_columns_configuration() -> None:
    columns = Message.__table__.c

    assert columns.conversation_id.type.python_type is uuid.UUID
    assert columns.conversation_id.nullable is False

    assert isinstance(columns.role.type, String)
    assert columns.role.type.length == 20
    assert columns.role.nullable is False

    assert isinstance(columns.content.type, Text)
    assert columns.content.nullable is False

    assert isinstance(columns.created_at.type, DateTime)
    assert columns.created_at.type.timezone is True
    assert columns.created_at.nullable is False
    assert callable(columns.created_at.default.arg)


def test_message_foreign_key_configuration() -> None:
    foreign_keys = Message.__table__.c.conversation_id.foreign_keys

    assert len(foreign_keys) == 1

    foreign_key = next(iter(foreign_keys))

    assert isinstance(foreign_key, ForeignKey)
    assert foreign_key.target_fullname == "conversations.id"
    assert foreign_key.ondelete == "CASCADE"


def test_message_role_check_constraint() -> None:
    constraints = Message.__table__.constraints

    role_constraint = next(
        constraint
        for constraint in constraints
        if isinstance(constraint, CheckConstraint)
    )

    assert role_constraint.name == "ck_messages_role_valid"
    assert str(role_constraint.sqltext) == "role IN ('user', 'assistant')"


def test_message_chronological_index() -> None:
    indexes = {
        index.name: tuple(column.name for column in index.columns)
        for index in Message.__table__.indexes
    }

    assert indexes == {
        "ix_messages_conversation_created_at_id": (
            "conversation_id",
            "created_at",
            "id",
        ),
    }
