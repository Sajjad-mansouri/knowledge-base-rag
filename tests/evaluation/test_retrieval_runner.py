from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from docx import Document as DocxDocument

import tests.evaluation.retrieval_runner as retrieval_runner
from knowledge_base_rag.models.chunk import Chunk
from tests.evaluation.dataset import EvaluationQuestion
from tests.evaluation.ground_truth import (
    EvaluationChunk,
)
from tests.evaluation.retrieval_runner import (
    build_document_ground_truth,
    evaluate_question,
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


def test_builds_relevant_chunk_ids_for_expected_documents_and_sections() -> None:
    first_document_id = uuid4()
    second_document_id = uuid4()

    first_chunk_id = uuid4()
    second_chunk_id = uuid4()
    unrelated_chunk_id = uuid4()

    question = EvaluationQuestion(
        id="db_001",
        question="How do transactions handle deadlocks?",
        question_type="multi_hop",
        expected_sections=(
            "Database Deadlocks",
            "Transaction Retry Strategies",
        ),
        expected_documents=("database_transactions.md",),
    )

    documents = (
        SimpleNamespace(
            id=first_document_id,
            filename="database_transactions.docx",
        ),
        SimpleNamespace(
            id=second_document_id,
            filename="redis_and_caching.docx",
        ),
    )

    ground_truth = {
        first_document_id: {
            first_chunk_id: ("Database Deadlocks",),
            second_chunk_id: ("Transaction Retry Strategies",),
            unrelated_chunk_id: ("Isolation Levels",),
        },
        second_document_id: {
            uuid4(): ("Cache Strategies",),
        },
    }

    result = retrieval_runner.build_relevant_chunk_ids(
        question=question,
        documents=documents,  # type: ignore[arg-type]
        ground_truth=ground_truth,
    )

    assert result == frozenset(
        {
            str(first_chunk_id),
            str(second_chunk_id),
        }
    )


def test_rejects_missing_expected_document() -> None:
    question = EvaluationQuestion(
        id="db_001",
        question="What are ACID properties?",
        question_type="direct",
        expected_sections=("ACID Properties",),
        expected_documents=("database_transactions.md",),
    )

    with pytest.raises(ValueError, match="was not loaded"):
        retrieval_runner.build_relevant_chunk_ids(
            question=question,
            documents=(),  # type: ignore[arg-type]
            ground_truth={},
        )


def test_rejects_missing_expected_section() -> None:
    document_id = uuid4()

    question = EvaluationQuestion(
        id="db_001",
        question="What are ACID properties?",
        question_type="direct",
        expected_sections=("ACID Properties",),
        expected_documents=("database_transactions.md",),
    )

    documents = (
        SimpleNamespace(
            id=document_id,
            filename="database_transactions.docx",
        ),
    )

    ground_truth = {
        document_id: {
            uuid4(): ("Isolation Levels",),
        },
    }

    with pytest.raises(ValueError, match="Expected sections are missing"):
        retrieval_runner.build_relevant_chunk_ids(
            question=question,
            documents=documents,  # type: ignore[arg-type]
            ground_truth=ground_truth,
        )


@pytest.mark.asyncio
async def test_evaluates_question_and_calculates_retrieval_metrics() -> None:
    document_id = uuid4()
    relevant_chunk_id = uuid4()
    unrelated_chunk_id = uuid4()

    question = EvaluationQuestion(
        id="db_001",
        question="What are ACID properties?",
        question_type="direct",
        expected_sections=("ACID Properties",),
        expected_documents=("database_transactions.md",),
    )

    documents = (
        SimpleNamespace(
            id=document_id,
            filename="database_transactions.docx",
        ),
    )

    ground_truth = {
        document_id: {
            relevant_chunk_id: ("ACID Properties",),
            uuid4(): ("Isolation Levels",),
        },
    }

    retrieved_chunks = [
        SimpleNamespace(chunk_id=unrelated_chunk_id),
        SimpleNamespace(chunk_id=relevant_chunk_id),
    ]

    retrieval_service = SimpleNamespace(
        search=AsyncMock(return_value=retrieved_chunks),
    )

    result = await evaluate_question(
        retrieval_service=retrieval_service,  # type: ignore[arg-type]
        question=question,
        documents=documents,  # type: ignore[arg-type]
        ground_truth=ground_truth,
        limit=5,
    )

    assert result.question_id == "db_001"
    assert result.question_type == "direct"
    assert result.retrieved_chunk_ids == (
        str(unrelated_chunk_id),
        str(relevant_chunk_id),
    )
    assert result.relevant_chunk_ids == frozenset({str(relevant_chunk_id)})
    assert result.expected_sections == frozenset({"ACID Properties"})
    assert result.retrieved_sections == (
        (),
        ("ACID Properties",),
    )

    assert result.recall_at_k == 1.0
    assert result.precision_at_k == 0.2
    assert result.reciprocal_rank == 0.5
    assert result.hit_rate_at_k == 1.0
    assert result.section_coverage_at_k == 1.0

    retrieval_service.search.assert_awaited_once_with(
        query=question.question,
        document_ids=(document_id,),
        limit=5,
    )


@pytest.mark.asyncio
async def test_evaluates_multi_hop_question_section_coverage() -> None:
    document_id = uuid4()
    first_chunk_id = uuid4()
    second_chunk_id = uuid4()
    unrelated_chunk_id = uuid4()

    question = EvaluationQuestion(
        id="db_002",
        question="How do deadlocks affect transaction retries?",
        question_type="multi_hop",
        expected_sections=(
            "Database Deadlocks",
            "Transaction Retry Strategies",
        ),
        expected_documents=("database_transactions.md",),
    )

    documents = (
        SimpleNamespace(
            id=document_id,
            filename="database_transactions.docx",
        ),
    )

    ground_truth = {
        document_id: {
            first_chunk_id: ("Database Deadlocks",),
            second_chunk_id: ("Transaction Retry Strategies",),
            unrelated_chunk_id: ("Isolation Levels",),
        },
    }

    retrieval_service = SimpleNamespace(
        search=AsyncMock(
            return_value=[
                SimpleNamespace(chunk_id=first_chunk_id),
                SimpleNamespace(chunk_id=unrelated_chunk_id),
                SimpleNamespace(chunk_id=second_chunk_id),
            ]
        ),
    )

    result = await evaluate_question(
        retrieval_service=retrieval_service,  # type: ignore[arg-type]
        question=question,
        documents=documents,  # type: ignore[arg-type]
        ground_truth=ground_truth,
        limit=3,
    )

    assert result.relevant_chunk_ids == frozenset(
        {
            str(first_chunk_id),
            str(second_chunk_id),
        }
    )
    assert result.retrieved_sections == (
        ("Database Deadlocks",),
        ("Isolation Levels",),
        ("Transaction Retry Strategies",),
    )
    assert result.recall_at_k == 1.0
    assert result.precision_at_k == pytest.approx(2 / 3)
    assert result.reciprocal_rank == 1.0
    assert result.hit_rate_at_k == 1.0
    assert result.section_coverage_at_k == 1.0


@pytest.mark.asyncio
async def test_evaluates_unanswerable_question_without_metrics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = uuid4()
    retrieved_chunk_id = uuid4()

    question = EvaluationQuestion(
        id="db_003",
        question="What is an unrelated concept?",
        question_type="unanswerable",
        expected_sections=(),
        expected_documents=(),
    )

    documents = (
        SimpleNamespace(
            id=document_id,
            filename="database_transactions.docx",
        ),
    )

    retrieval_service = SimpleNamespace(
        search=AsyncMock(
            return_value=[
                SimpleNamespace(chunk_id=retrieved_chunk_id),
            ],
        ),
    )

    relevant_chunks_mock = MagicMock(
        side_effect=AssertionError(
            "Unanswerable questions must not build relevant chunks."
        ),
    )

    monkeypatch.setattr(
        retrieval_runner,
        "build_relevant_chunk_ids",
        relevant_chunks_mock,
    )

    result = await evaluate_question(
        retrieval_service=retrieval_service,  # type: ignore[arg-type]
        question=question,
        documents=documents,  # type: ignore[arg-type]
        ground_truth={},
        limit=5,
    )

    assert result.question_id == "db_003"
    assert result.question_type == "unanswerable"
    assert result.retrieved_chunk_ids == (str(retrieved_chunk_id),)
    assert result.relevant_chunk_ids == frozenset()
    assert result.expected_sections == frozenset()
    assert result.retrieved_sections == ((),)

    assert result.recall_at_k is None
    assert result.precision_at_k is None
    assert result.reciprocal_rank is None
    assert result.hit_rate_at_k is None
    assert result.section_coverage_at_k is None

    retrieval_service.search.assert_awaited_once()
    relevant_chunks_mock.assert_not_called()


@pytest.mark.asyncio
async def test_runs_evaluation_for_all_questions_and_aggregates_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    questions = (object(), object())
    documents = ()
    ground_truth = {}

    first_result = object()
    second_result = object()
    expected_summary = object()

    evaluate_mock = AsyncMock(
        side_effect=[first_result, second_result],
    )
    aggregate_mock = MagicMock(return_value=expected_summary)

    monkeypatch.setattr(
        retrieval_runner,
        "evaluate_question",
        evaluate_mock,
    )
    monkeypatch.setattr(
        retrieval_runner,
        "aggregate_results",
        aggregate_mock,
    )

    result = await retrieval_runner.run_retrieval_evaluation(
        retrieval_service=object(),  # type: ignore[arg-type]
        dataset=SimpleNamespace(questions=questions),  # type: ignore[arg-type]
        documents=documents,
        ground_truth=ground_truth,
        limit=3,
    )

    assert result is expected_summary
    assert evaluate_mock.await_count == 2

    assert evaluate_mock.await_args_list[0].kwargs["question"] is questions[0]
    assert evaluate_mock.await_args_list[1].kwargs["question"] is questions[1]

    aggregate_mock.assert_called_once_with(
        (first_result, second_result),
    )
