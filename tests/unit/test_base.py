from knowledge_base_rag.core.base import Base
from knowledge_base_rag.models.document import Document


def test_base_metadata_registers_document_table() -> None:
    assert "documents" in Base.metadata.tables
    assert Base.metadata.tables["documents"] is Document.__table__
