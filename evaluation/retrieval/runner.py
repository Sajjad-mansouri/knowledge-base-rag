from pathlib import Path
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from evaluation.common.dataset import EvaluationDataset, EvaluationQuestion
from evaluation.retrieval.aggregation import aggregate_results
from evaluation.retrieval.ground_truth import (
    EvaluationChunk,
    EvaluationSection,
    build_chunk_section_mapping,
    extract_sections,
)
from evaluation.retrieval.metrics import (
    hit_rate_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    section_coverage_at_k,
)
from evaluation.retrieval.results import EvaluationSummary, QuestionEvaluationResult
from knowledge_base_rag.documents.extraction import extract_docx
from knowledge_base_rag.models.chunk import Chunk
from knowledge_base_rag.models.document import Document
from knowledge_base_rag.retrieval.service import RetrievalService
from knowledge_base_rag.storage.local import LocalStorage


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
        Path(__file__).resolve().parents[1]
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


def build_relevant_chunk_ids(
    question: EvaluationQuestion,
    documents: tuple[Document, ...],
    ground_truth: dict[UUID, dict[UUID, tuple[str, ...]]],
) -> frozenset[str]:
    """Build the set of relevant persisted chunk IDs for an evaluation question."""

    document_by_filename = {
        document.filename.removesuffix(".docx") + ".md": document
        for document in documents
    }

    relevant_chunk_ids: set[str] = set()

    for expected_document in question.expected_documents:
        document = document_by_filename.get(expected_document)

        if document is None:
            raise ValueError(
                f"Expected evaluation document {expected_document!r} was not loaded."
            )

        document_ground_truth = ground_truth.get(document.id)

        if document_ground_truth is None:
            raise ValueError(f"Ground truth is missing for {expected_document!r}.")

        available_sections = {
            section
            for sections in document_ground_truth.values()
            for section in sections
        }

        missing_sections = set(question.expected_sections) - available_sections

        if missing_sections:
            raise ValueError(
                f"Expected sections are missing from {expected_document!r}: "
                f"{sorted(missing_sections)}."
            )

        for chunk_id, sections in document_ground_truth.items():
            if set(sections) & set(question.expected_sections):
                relevant_chunk_ids.add(str(chunk_id))

    return frozenset(relevant_chunk_ids)


async def evaluate_question(
    retrieval_service: RetrievalService,
    question: EvaluationQuestion,
    documents: tuple[Document, ...],
    ground_truth: dict[UUID, dict[UUID, tuple[str, ...]]],
    limit: int = 5,
) -> QuestionEvaluationResult:
    """Evaluate retrieval quality for a single question."""

    document_ids = tuple(document.id for document in documents)

    retrieved_chunks = await retrieval_service.search(
        query=question.question,
        document_ids=document_ids,
        limit=limit,
    )

    retrieved_chunk_ids = tuple(str(chunk.chunk_id) for chunk in retrieved_chunks)

    chunk_sections = {
        chunk_id: sections
        for document_mapping in ground_truth.values()
        for chunk_id, sections in document_mapping.items()
    }

    retrieved_sections = tuple(
        chunk_sections.get(chunk.chunk_id, ()) for chunk in retrieved_chunks
    )

    if question.question_type == "unanswerable":
        return QuestionEvaluationResult(
            question_id=question.id,
            question_type=question.question_type,
            retrieved_chunk_ids=retrieved_chunk_ids,
            relevant_chunk_ids=frozenset(),
            expected_sections=frozenset(),
            retrieved_sections=retrieved_sections,
            recall_at_k=None,
            precision_at_k=None,
            reciprocal_rank=None,
            hit_rate_at_k=None,
            section_coverage_at_k=None,
        )

    relevant_chunk_ids = build_relevant_chunk_ids(
        question=question,
        documents=documents,
        ground_truth=ground_truth,
    )
    expected_sections = frozenset(question.expected_sections)

    return QuestionEvaluationResult(
        question_id=question.id,
        question_type=question.question_type,
        retrieved_chunk_ids=retrieved_chunk_ids,
        relevant_chunk_ids=relevant_chunk_ids,
        expected_sections=expected_sections,
        retrieved_sections=retrieved_sections,
        recall_at_k=recall_at_k(retrieved_chunk_ids, relevant_chunk_ids, limit),
        precision_at_k=precision_at_k(retrieved_chunk_ids, relevant_chunk_ids, limit),
        reciprocal_rank=reciprocal_rank(
            retrieved_chunk_ids,
            relevant_chunk_ids,
            limit,
        ),
        hit_rate_at_k=hit_rate_at_k(
            ((retrieved_chunk_ids, relevant_chunk_ids),),
            limit,
        ),
        section_coverage_at_k=section_coverage_at_k(
            retrieved_sections,
            expected_sections,
            limit,
        ),
    )


async def run_retrieval_evaluation(
    retrieval_service: RetrievalService,
    dataset: EvaluationDataset,
    documents: tuple[Document, ...],
    ground_truth: dict[UUID, dict[UUID, tuple[str, ...]]],
    limit: int = 5,
) -> EvaluationSummary:
    """Run retrieval evaluation for the complete dataset."""

    results = []

    for question in dataset.questions:
        result = await evaluate_question(
            retrieval_service=retrieval_service,
            question=question,
            documents=documents,
            ground_truth=ground_truth,
            limit=limit,
        )
        results.append(result)

    return aggregate_results(tuple(results))
