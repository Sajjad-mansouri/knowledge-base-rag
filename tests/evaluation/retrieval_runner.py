from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from knowledge_base_rag.models.chunk import Chunk
from tests.evaluation.ground_truth import EvaluationChunk


async def load_evaluation_chunks(
    session: AsyncSession,
    document_id: UUID,
) -> tuple[EvaluationChunk, ...]:
    """Load persisted chunks for a document without loading embeddings."""

    statement = (
        select(
            Chunk.chunk_index,
            Chunk.content,
        )
        .where(Chunk.document_id == document_id)
        .order_by(Chunk.chunk_index.asc())
    )

    result = await session.execute(statement)

    return tuple(
        EvaluationChunk(
            chunk_index=row.chunk_index,
            content=row.content,
        )
        for row in result.all()
    )
