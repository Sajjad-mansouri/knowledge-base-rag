import uuid

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from knowledge_base_rag.models.chunk import Chunk
from knowledge_base_rag.models.document import Document
from knowledge_base_rag.retrieval.repository import (
    SQLAlchemyRetrievalRepository,
)


def create_document(
    filename: str,
    status: str = "ready",
) -> Document:
    return Document(
        filename=filename,
        storage_path=f"documents/{uuid.uuid4()}.pdf",
        file_type="pdf",
        file_size=1024,
        checksum=uuid.uuid4().hex + uuid.uuid4().hex,
        status=status,
    )


def create_embedding(
    first: float,
    second: float = 0.0,
) -> list[float]:
    return [first, second] + [0.0] * 1534


@pytest.mark.asyncio
async def test_retrieval_returns_chunks_in_similarity_order(
    db_session: AsyncSession,
) -> None:
    document = create_document("architecture.pdf")
    db_session.add(document)
    await db_session.flush()

    chunks = [
        Chunk(
            document_id=document.id,
            content="Orthogonal chunk.",
            chunk_index=0,
            page_number=1,
            token_count=2,
            embedding=create_embedding(0.0, 1.0),
        ),
        Chunk(
            document_id=document.id,
            content="Partially similar chunk.",
            chunk_index=1,
            page_number=2,
            token_count=3,
            embedding=create_embedding(0.8, 0.6),
        ),
        Chunk(
            document_id=document.id,
            content="Exact match chunk.",
            chunk_index=2,
            page_number=3,
            token_count=3,
            embedding=create_embedding(1.0),
        ),
    ]
    db_session.add_all(chunks)
    await db_session.flush()

    repository = SQLAlchemyRetrievalRepository(db_session)

    results = await repository.search(
        query_embedding=create_embedding(1.0),
        document_ids=[document.id],
        limit=3,
    )

    assert len(results) == 3
    assert [item.content for item in results] == [
        "Exact match chunk.",
        "Partially similar chunk.",
        "Orthogonal chunk.",
    ]
    assert [item.similarity for item in results] == pytest.approx(
        [1.0, 0.8, 0.0],
        abs=1e-5,
    )
    assert all(item.filename == "architecture.pdf" for item in results)


@pytest.mark.asyncio
async def test_retrieval_respects_document_scope_and_ready_status(
    db_session: AsyncSession,
) -> None:
    allowed_document = create_document("allowed.pdf")
    outside_document = create_document("outside.pdf")
    processing_document = create_document(
        "processing.pdf",
        status="processing",
    )

    db_session.add_all([allowed_document, outside_document, processing_document])
    await db_session.flush()

    db_session.add_all(
        [
            Chunk(
                document_id=allowed_document.id,
                content="Allowed chunk.",
                chunk_index=0,
                page_number=1,
                token_count=2,
                embedding=create_embedding(0.8, 0.6),
            ),
            Chunk(
                document_id=outside_document.id,
                content="Out-of-scope chunk.",
                chunk_index=0,
                page_number=1,
                token_count=2,
                embedding=create_embedding(1.0),
            ),
            Chunk(
                document_id=processing_document.id,
                content="Not-ready chunk.",
                chunk_index=0,
                page_number=1,
                token_count=2,
                embedding=create_embedding(1.0),
            ),
        ]
    )
    await db_session.flush()

    repository = SQLAlchemyRetrievalRepository(db_session)

    results = await repository.search(
        query_embedding=create_embedding(1.0),
        document_ids=[allowed_document.id, processing_document.id],
        limit=10,
    )

    assert len(results) == 1
    assert results[0].content == "Allowed chunk."
    assert results[0].document_id == allowed_document.id


@pytest.mark.asyncio
async def test_retrieval_respects_result_limit(
    db_session: AsyncSession,
) -> None:
    document = create_document("multiple-chunks.pdf")
    db_session.add(document)
    await db_session.flush()

    db_session.add_all(
        [
            Chunk(
                document_id=document.id,
                content=f"Chunk {index}.",
                chunk_index=index,
                page_number=1,
                token_count=2,
                embedding=create_embedding(1.0, index * 0.1),
            )
            for index in range(3)
        ]
    )
    await db_session.flush()

    repository = SQLAlchemyRetrievalRepository(db_session)

    results = await repository.search(
        query_embedding=create_embedding(1.0),
        document_ids=[document.id],
        limit=2,
    )

    assert len(results) == 2


@pytest.mark.asyncio
async def test_retrieval_returns_empty_list_for_empty_document_scope(
    db_session: AsyncSession,
) -> None:
    repository = SQLAlchemyRetrievalRepository(db_session)

    results = await repository.search(
        query_embedding=create_embedding(1.0),
        document_ids=[],
        limit=10,
    )

    assert results == []


@pytest.mark.asyncio
async def test_retrieval_uses_chunk_id_as_tie_breaker(
    db_session: AsyncSession,
) -> None:
    document = create_document("tied-chunks.pdf")
    db_session.add(document)
    await db_session.flush()

    larger_id = uuid.UUID("00000000-0000-0000-0000-000000000002")
    smaller_id = uuid.UUID("00000000-0000-0000-0000-000000000001")

    db_session.add_all(
        [
            Chunk(
                id=larger_id,
                document_id=document.id,
                content="Larger ID chunk.",
                chunk_index=0,
                page_number=1,
                token_count=3,
                embedding=create_embedding(1.0),
            ),
            Chunk(
                id=smaller_id,
                document_id=document.id,
                content="Smaller ID chunk.",
                chunk_index=1,
                page_number=1,
                token_count=3,
                embedding=create_embedding(1.0),
            ),
        ]
    )
    await db_session.flush()

    repository = SQLAlchemyRetrievalRepository(db_session)

    results = await repository.search(
        query_embedding=create_embedding(1.0),
        document_ids=[document.id],
        limit=2,
    )

    assert [item.chunk_id for item in results] == [smaller_id, larger_id]
    assert [item.content for item in results] == [
        "Smaller ID chunk.",
        "Larger ID chunk.",
    ]
