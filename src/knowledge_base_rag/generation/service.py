from collections.abc import Sequence
from uuid import UUID

from knowledge_base_rag.generation.base import GenerationProvider
from knowledge_base_rag.generation.context import (
    SYSTEM_INSTRUCTION,
    ContextBuilder,
)
from knowledge_base_rag.generation.schemas import (
    RAGResponse,
    SourceReference,
)
from knowledge_base_rag.retrieval.service import RetrievalService

NO_CONTEXT_ANSWER = (
    "I couldn't find sufficient information in the provided "
    "documents to answer this question."
)


class RAGError(Exception):
    """Raised when the RAG pipeline fails."""


class RAGService:
    """Orchestrate retrieval, context construction, and answer generation."""

    def __init__(
        self,
        *,
        retrieval_service: RetrievalService,
        context_builder: ContextBuilder,
        generation_provider: GenerationProvider,
    ) -> None:
        self._retrieval_service = retrieval_service
        self._context_builder = context_builder
        self._generation_provider = generation_provider

    async def answer(
        self,
        *,
        question: str,
        document_ids: Sequence[UUID],
    ) -> RAGResponse:
        normalized_question = question.strip()

        if not normalized_question:
            raise ValueError("Question must not be empty.")

        try:
            retrieved_chunks = await self._retrieval_service.search(
                query=normalized_question,
                document_ids=document_ids,
            )
        except Exception as exc:
            raise RAGError("Document retrieval failed.") from exc

        if not retrieved_chunks:
            return RAGResponse(
                answer=NO_CONTEXT_ANSWER,
                behavior="abstain",
                sources=(),
            )

        try:
            built_context = await self._context_builder.build(
                question=normalized_question,
                chunks=retrieved_chunks,
            )
        except Exception as exc:
            raise RAGError("Context construction failed.") from exc

        if not built_context.included_chunks:
            return RAGResponse(
                answer=NO_CONTEXT_ANSWER,
                behavior="abstain",
                sources=(),
            )

        try:
            generation_result = await self._generation_provider.generate(
                system_instruction=SYSTEM_INSTRUCTION,
                prompt=built_context.prompt,
            )
        except Exception as exc:
            raise RAGError("Answer generation failed.") from exc

        sources = tuple(
            SourceReference(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                filename=chunk.filename,
                chunk_index=chunk.chunk_index,
                page_number=chunk.page_number,
                similarity=chunk.similarity,
            )
            for chunk in built_context.included_chunks
        )

        return RAGResponse(
            answer=generation_result.answer,
            behavior=generation_result.behavior,
            sources=sources,
        )
