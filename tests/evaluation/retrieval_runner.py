from pathlib import Path
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from knowledge_base_rag.documents.extraction import extract_docx
from knowledge_base_rag.models.chunk import Chunk
from knowledge_base_rag.models.document import Document
from knowledge_base_rag.storage.local import LocalStorage
from tests.evaluation.ground_truth import (
    EvaluationChunk,
    EvaluationSection,
    build_chunk_section_mapping,
    extract_sections,
)


def extract_evaluation_document_text(content: bytes) -> str:
    """Extract normalized source text from an evaluation DOCX document."""

    return extract_docx(content).full_text


def build_document_ground_truth(
    markdown_path: Path,
    extracted_text: str,
    chunks: tuple[EvaluationChunk, ...],
) -> dict[UUID, tuple[str, ...]]:
    """Build section mappings for persisted chunks using Markdown ground truth."""

    markdown = markdown_path.read_text(encoding="utf-8")
    sections: tuple[EvaluationSection, ...] = extract_sections(markdown)

    if not sections:
        raise ValueError(f"No evaluation sections found in {markdown_path.name}.")

    section_mapping = build_chunk_section_mapping(
        extracted_text=extracted_text,
        sections=sections,
        chunks=chunks,
    )

    return build_chunk_section_mapping_by_id(chunks, section_mapping)


async def load_document_ground_truth(
    session: AsyncSession,
    storage: LocalStorage,
    document: Document,
) -> dict[UUID, tuple[str, ...]]:
    """Load a document's persisted chunks and build its section mapping."""

    stored_content = await storage.read(Path(document.storage_path))
    extracted_text = extract_evaluation_document_text(stored_content)

    chunks = await load_evaluation_chunks(
        session=session,
        document_id=document.id,
    )

    markdown_path = (
        Path(__file__).parent
        / "datasets"
        / "documents"
        / f"{Path(document.filename).stem}.md"
    )

    return build_document_ground_truth(
        markdown_path=markdown_path,
        extracted_text=extracted_text,
        chunks=chunks,
    )


async def load_evaluation_chunks(
    session: AsyncSession,
    document_id: UUID,
) -> tuple[EvaluationChunk, ...]:
    """Load persisted chunks for a document without loading embeddings."""

    statement = (
        select(
            Chunk.id,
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
            chunk_id=row.id,
        )
        for row in result.all()
    )


async def load_evaluation_ground_truth(
    session: AsyncSession,
    storage: LocalStorage,
    documents: tuple[Document, ...],
) -> dict[UUID, dict[UUID, tuple[str, ...]]]:
    """Load section mappings for all evaluation documents."""

    ground_truth = {}

    for document in documents:
        ground_truth[document.id] = await load_document_ground_truth(
            session=session,
            storage=storage,
            document=document,
        )

    return ground_truth


def build_chunk_section_mapping_by_id(
    chunks: tuple[EvaluationChunk, ...],
    section_mapping: dict[int, tuple[str, ...]],
) -> dict[UUID, tuple[str, ...]]:
    """Build a mapping from persisted chunk IDs to covered sections."""

    return {
        chunk.chunk_id: section_mapping[chunk.chunk_index]
        for chunk in chunks
        if chunk.chunk_id is not None and chunk.chunk_index in section_mapping
    }
