import uuid

from sqlalchemy import BigInteger, DateTime, String, Text

from knowledge_base_rag.core.base import Base
from knowledge_base_rag.models.document import Document


def test_document_is_registered_in_base_metadata() -> None:
    assert Document.__tablename__ == "documents"
    assert Document.__table__ in Base.metadata.tables.values()


def test_document_primary_key_configuration() -> None:
    column = Document.__table__.c.id

    assert column.primary_key is True
    assert column.type.python_type is uuid.UUID


def test_document_columns_configuration() -> None:
    columns = Document.__table__.c

    assert isinstance(columns.filename.type, String)
    assert columns.filename.type.length == 255

    assert isinstance(columns.storage_path.type, String)
    assert columns.storage_path.type.length == 1024
    assert columns.storage_path.unique is True

    assert isinstance(columns.file_type.type, String)
    assert columns.file_type.type.length == 10

    assert isinstance(columns.file_size.type, BigInteger)
    assert isinstance(columns.checksum.type, String)
    assert columns.checksum.type.length == 64

    assert isinstance(columns.status.type, String)
    assert columns.status.type.length == 20

    assert isinstance(columns.error_message.type, Text)
    assert columns.error_message.nullable is True

    assert isinstance(columns.created_at.type, DateTime)
    assert columns.created_at.type.timezone is True

    assert isinstance(columns.updated_at.type, DateTime)
    assert columns.updated_at.type.timezone is True


def test_document_default_values_configuration() -> None:
    columns = Document.__table__.c

    assert columns.id.default.is_callable is True
    assert columns.status.default.arg == "uploaded"
    assert callable(columns.created_at.default.arg)
    assert callable(columns.updated_at.default.arg)
    assert callable(columns.updated_at.onupdate.arg)


def test_document_check_constraints() -> None:
    constraint_names = {
        constraint.name for constraint in Document.__table__.constraints
    }

    assert "ck_documents_file_size_positive" in constraint_names
    assert "ck_documents_checksum_length" in constraint_names
    assert "ck_documents_status_valid" in constraint_names
