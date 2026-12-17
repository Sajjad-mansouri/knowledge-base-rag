from collections.abc import Sequence
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from knowledge_base_rag.models.chunk import Chunk
from knowledge_base_rag.models.document import Document
from knowledge_base_rag.retrieval.base import RetrievedChunk


class SQLAlchemyRetrievalRepository:
    """PostgreSQL-backed semantic retrieval repository."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def search(
        self,
        query_embedding: Sequence[float],
        document_ids: Sequence[UUID],
        limit: int,
    ) -> list[RetrievedChunk]:
        """Retrieve the most similar chunks from the allowed documents."""

        if not document_ids or limit <= 0:
            return []

        query_vector = list(query_embedding)
        cosine_distance = Chunk.embedding.cosine_distance(query_vector)

        statement = (
            select(
                Chunk.id,
                Chunk.document_id,
                Document.filename,
                Chunk.content,
                Chunk.chunk_index,
                Chunk.page_number,
                (1 - cosine_distance).label("similarity"),
            )
            .join(Document, Document.id == Chunk.document_id)
            .where(
                Chunk.document_id.in_(document_ids),
                Document.status == "ready",
            )
            .order_by(cosine_distance.asc(), Chunk.id.asc())
            .limit(limit)
        )

        result = await self.session.execute(statement)
        rows = result.all()

        return [
            RetrievedChunk(
                chunk_id=row.id,
                document_id=row.document_id,
                filename=row.filename,
                content=row.content,
                chunk_index=row.chunk_index,
                page_number=row.page_number,
                similarity=float(row.similarity),
            )
            for row in rows
        ]
