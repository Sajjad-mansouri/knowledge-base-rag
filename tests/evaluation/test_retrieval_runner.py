from uuid import uuid4

import pytest

from knowledge_base_rag.models.chunk import Chunk
from tests.evaluation.ground_truth import EvaluationChunk
from tests.evaluation.retrieval_runner import load_evaluation_chunks


@pytest.mark.asyncio
async def test_loads_evaluation_chunks_without_embeddings() -> None:
    document_id = uuid4()

    class FakeResult:
        def all(self) -> list[object]:
            return [
                type("Row", (), {"chunk_index": 0, "content": "First chunk"})(),
                type("Row", (), {"chunk_index": 1, "content": "Second chunk"})(),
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
        EvaluationChunk(chunk_index=0, content="First chunk"),
        EvaluationChunk(chunk_index=1, content="Second chunk"),
    )
    assert list(session.statement.selected_columns) == [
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
