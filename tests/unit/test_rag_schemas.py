from dataclasses import FrozenInstanceError
from uuid import uuid4

import pytest

from knowledge_base_rag.generation.schemas import RAGResponse, SourceReference


def test_source_reference_stores_source_metadata() -> None:
    chunk_id = uuid4()
    document_id = uuid4()

    source = SourceReference(
        chunk_id=chunk_id,
        document_id=document_id,
        filename="report.pdf",
        chunk_index=2,
        page_number=3,
        similarity=0.92,
    )

    assert source.chunk_id == chunk_id
    assert source.document_id == document_id
    assert source.filename == "report.pdf"
    assert source.chunk_index == 2
    assert source.page_number == 3
    assert source.similarity == 0.92


def test_source_reference_supports_unknown_page_number() -> None:
    source = SourceReference(
        chunk_id=uuid4(),
        document_id=uuid4(),
        filename="report.docx",
        chunk_index=0,
        page_number=None,
        similarity=0.85,
    )

    assert source.page_number is None


def test_source_reference_is_immutable() -> None:
    source = SourceReference(
        chunk_id=uuid4(),
        document_id=uuid4(),
        filename="report.pdf",
        chunk_index=0,
        page_number=1,
        similarity=0.9,
    )

    with pytest.raises(FrozenInstanceError):
        source.filename = "modified.pdf"  # type: ignore[misc]


def test_rag_response_stores_answer_and_sources() -> None:
    source = SourceReference(
        chunk_id=uuid4(),
        document_id=uuid4(),
        filename="report.pdf",
        chunk_index=1,
        page_number=2,
        similarity=0.95,
    )

    response = RAGResponse(
        answer="The document describes the proposed method.",
        behavior="answer",
        sources=(source,),
    )

    assert response.answer == "The document describes the proposed method."
    assert response.sources == (source,)


def test_rag_response_supports_empty_sources() -> None:
    response = RAGResponse(
        answer=(
            "I couldn't find sufficient information in the provided "
            "documents to answer this question."
        ),
        behavior="abstain",
        sources=(),
    )

    assert response.sources == ()


def test_rag_response_is_immutable() -> None:
    response = RAGResponse(
        answer="The available context is insufficient to answer the question.",
        behavior="abstain",
        sources=(),
    )

    with pytest.raises(FrozenInstanceError):
        response.answer = "Modified answer."  # type: ignore[misc]
