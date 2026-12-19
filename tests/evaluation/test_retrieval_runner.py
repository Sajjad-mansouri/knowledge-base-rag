from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from docx import Document as DocxDocument

import tests.evaluation.retrieval_runner as retrieval_runner
from knowledge_base_rag.models.chunk import Chunk
from tests.evaluation.ground_truth import (
    EvaluationChunk,
)
from tests.evaluation.retrieval_runner import (
    build_document_ground_truth,
    extract_evaluation_document_text,
    load_evaluation_chunks,
)


@pytest.mark.asyncio
async def test_loads_evaluation_chunks_without_embeddings() -> None:
    document_id = uuid4()
    first_chunk_id = uuid4()
    second_chunk_id = uuid4()

    class FakeResult:
        def all(self) -> list[object]:
            return [
                type(
                    "Row",
                    (),
                    {
                        "id": first_chunk_id,
                        "chunk_index": 0,
                        "content": "First chunk",
                    },
                )(),
                type(
                    "Row",
                    (),
                    {
                        "id": second_chunk_id,
                        "chunk_index": 1,
                        "content": "Second chunk",
                    },
                )(),
            ]

    class FakeSession:
        statement = None

        async def execute(self, statement: object) -> FakeResult:
            self.statement = statement
            return FakeResult()

    session = FakeSession()

    chunks = await load_evaluation_chunks(
        session=session,  # type: ignore[arg-type]
        document_id=document_id,
    )

    assert chunks == (
        EvaluationChunk(
            chunk_id=first_chunk_id,
            chunk_index=0,
            content="First chunk",
        ),
        EvaluationChunk(
            chunk_id=second_chunk_id,
            chunk_index=1,
            content="Second chunk",
        ),
    )

    assert list(session.statement.selected_columns) == [
        Chunk.id,
        Chunk.chunk_index,
        Chunk.content,
    ]

    compiled = session.statement.compile()
    assert "document_id" in str(compiled)
    assert "ORDER BY chunks.chunk_index ASC" in str(compiled)


@pytest.mark.asyncio
async def test_returns_empty_tuple_when_document_has_no_chunks() -> None:
    class FakeResult:
        def all(self) -> list[object]:
            return []

    class FakeSession:
        async def execute(self, statement: object) -> FakeResult:
            return FakeResult()

    chunks = await load_evaluation_chunks(
        session=FakeSession(),  # type: ignore[arg-type]
        document_id=uuid4(),
    )

    assert chunks == ()


def test_extracts_evaluation_document_text_from_docx() -> None:
    document = DocxDocument()
    document.add_paragraph("Introduction")
    document.add_paragraph("Database transactions")

    buffer = BytesIO()
    document.save(buffer)

    extracted_text = extract_evaluation_document_text(buffer.getvalue())

    assert extracted_text == "Introduction\nDatabase transactions"


def test_builds_document_ground_truth(tmp_path: Path) -> None:
    markdown_path = tmp_path / "document.md"
    markdown_path.write_text(
        "## Transactions\n\n"
        "Transactions provide atomicity and consistency.\n\n"
        "## Isolation\n\n"
        "Isolation controls concurrent transactions.\n",
        encoding="utf-8",
    )

    extracted_text = (
        "Transactions\n"
        "Transactions provide atomicity and consistency.\n"
        "Isolation\n"
        "Isolation controls concurrent transactions."
    )
    first_chunk_id = uuid4()
    second_chunk_id = uuid4()

    chunks = (
        EvaluationChunk(
            chunk_id=first_chunk_id,
            chunk_index=0,
            content="Transactions\nTransactions provide atomicity and consistency.",
        ),
        EvaluationChunk(
            chunk_id=second_chunk_id,
            chunk_index=1,
            content="Isolation\nIsolation controls concurrent transactions.",
        ),
    )

    mapping = build_document_ground_truth(
        markdown_path=markdown_path,
        extracted_text=extracted_text,
        chunks=chunks,
    )

    assert mapping == {
        first_chunk_id: ("Transactions",),
        second_chunk_id: ("Isolation",),
    }


def test_rejects_markdown_without_sections(tmp_path: Path) -> None:
    markdown_path = tmp_path / "document.md"
    markdown_path.write_text(
        "Document content without level-two headings.",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="No evaluation sections found"):
        build_document_ground_truth(
            markdown_path=markdown_path,
            extracted_text="Document content without level-two headings.",
            chunks=(),
        )


@pytest.mark.asyncio
async def test_loads_document_ground_truth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = SimpleNamespace(
        id=uuid4(),
        filename="database_transactions.docx",
        storage_path="evaluation/database_transactions.docx",
    )
    stored_content = b"docx content"
    extracted_text = "Extracted document text"
    chunk_id = uuid4()
    expected_mapping = {chunk_id: ("1. Database Transactions",)}

    chunks = [
        SimpleNamespace(
            id=chunk_id,
            chunk_index=0,
            content="First chunk",
        )
    ]

    storage = SimpleNamespace(
        read=AsyncMock(return_value=stored_content),
    )
    session = SimpleNamespace(
        execute=AsyncMock(
            return_value=SimpleNamespace(
                all=lambda: chunks,
            )
        )
    )

    extract_mock = MagicMock(return_value=extracted_text)
    build_mock = MagicMock(return_value=expected_mapping)

    monkeypatch.setattr(
        retrieval_runner,
        "extract_evaluation_document_text",
        extract_mock,
    )
    monkeypatch.setattr(
        retrieval_runner,
        "build_document_ground_truth",
        build_mock,
    )

    result = await retrieval_runner.load_document_ground_truth(
        session=session,
        storage=storage,
        document=document,
    )

    assert result == expected_mapping

    storage.read.assert_awaited_once_with(Path(document.storage_path))
    session.execute.assert_awaited_once()
    extract_mock.assert_called_once_with(stored_content)

    build_mock.assert_called_once()
    assert build_mock.call_args.kwargs["extracted_text"] == extracted_text
    assert build_mock.call_args.kwargs["chunks"] == (
        EvaluationChunk(
            chunk_id=chunk_id,
            chunk_index=0,
            content="First chunk",
        ),
    )
    assert build_mock.call_args.kwargs["markdown_path"].name == (
        "database_transactions.md"
    )


@pytest.mark.asyncio
async def test_loads_ground_truth_for_all_documents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    documents = (
        SimpleNamespace(id=uuid4()),
        SimpleNamespace(id=uuid4()),
    )
    expected_mappings = (
        {uuid4(): ("Transactions",)},
        {uuid4(): ("Redis",)},
    )

    load_mock = AsyncMock(side_effect=expected_mappings)

    monkeypatch.setattr(
        retrieval_runner,
        "load_document_ground_truth",
        load_mock,
    )

    result = await retrieval_runner.load_evaluation_ground_truth(
        session=SimpleNamespace(),
        storage=SimpleNamespace(),
        documents=documents,
    )

    assert result == {
        documents[0].id: expected_mappings[0],
        documents[1].id: expected_mappings[1],
    }
    assert load_mock.await_count == 2


def test_builds_chunk_id_to_section_mapping() -> None:
    first_chunk_id = uuid4()
    second_chunk_id = uuid4()

    chunks = (
        EvaluationChunk(
            chunk_id=first_chunk_id,
            chunk_index=0,
            content="Transactions content",
        ),
        EvaluationChunk(
            chunk_id=second_chunk_id,
            chunk_index=1,
            content="Isolation content",
        ),
    )
    section_mapping = {
        0: ("Transactions",),
        1: ("Isolation", "Concurrency"),
    }

    mapping = retrieval_runner.build_chunk_section_mapping_by_id(
        chunks,
        section_mapping,
    )

    assert mapping == {
        first_chunk_id: ("Transactions",),
        second_chunk_id: ("Isolation", "Concurrency"),
    }
