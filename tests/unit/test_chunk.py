import uuid

from pgvector.sqlalchemy import Vector
from sqlalchemy import DateTime, ForeignKey, Integer, Text
from sqlalchemy.dialects.postgresql import JSONB

from knowledge_base_rag.core.base import Base
from knowledge_base_rag.models.chunk import Chunk
from knowledge_base_rag.models.document import Document


def test_chunk_is_registered_in_base_metadata() -> None:
    assert Chunk.__tablename__ == "chunks"
    assert Chunk.__table__ in Base.metadata.tables.values()


def test_chunk_primary_key_configuration() -> None:
    column = Chunk.__table__.c.id

    assert column.primary_key is True
    assert column.type.python_type is uuid.UUID
    assert column.default.is_callable is True


def test_chunk_columns_configuration() -> None:
    columns = Chunk.__table__.c

    assert isinstance(columns.document_id.type, type(Document.__table__.c.id.type))
    assert columns.document_id.nullable is False

    assert isinstance(columns.content.type, Text)
    assert columns.content.nullable is False

    assert isinstance(columns.chunk_index.type, Integer)
    assert columns.chunk_index.nullable is False

    assert isinstance(columns.page_number.type, Integer)
    assert columns.page_number.nullable is True

    assert isinstance(columns.token_count.type, Integer)
    assert columns.token_count.nullable is False

    assert isinstance(columns.embedding.type, Vector)
    assert columns.embedding.type.dim == 1536
    assert columns.embedding.nullable is False

    assert isinstance(columns.metadata.type, JSONB)
    assert columns.metadata.nullable is False
    assert columns.metadata.default.is_callable is True

    assert isinstance(columns.created_at.type, DateTime)
    assert columns.created_at.type.timezone is True
    assert columns.created_at.nullable is False


def test_chunk_foreign_key_configuration() -> None:
    foreign_keys = Chunk.__table__.c.document_id.foreign_keys

    assert len(foreign_keys) == 1

    foreign_key = next(iter(foreign_keys))

    assert isinstance(foreign_key, ForeignKey)
    assert foreign_key.target_fullname == "documents.id"
    assert foreign_key.ondelete == "CASCADE"


def test_chunk_constraints_configuration() -> None:
    constraints = Chunk.__table__.constraints

    constraint_names = {constraint.name for constraint in constraints}

    assert "uq_chunks_document_id_chunk_index" in constraint_names
    assert "ck_chunks_chunk_index_non_negative" in constraint_names
    assert "ck_chunks_token_count_non_negative" in constraint_names
    assert "ck_chunks_page_number_positive" in constraint_names


def test_chunk_unique_constraint_columns() -> None:
    unique_constraint = next(
        constraint
        for constraint in Chunk.__table__.constraints
        if constraint.name == "uq_chunks_document_id_chunk_index"
    )

    assert tuple(column.name for column in unique_constraint.columns) == (
        "document_id",
        "chunk_index",
    )
