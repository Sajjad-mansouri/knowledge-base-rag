from pathlib import Path

from knowledge_base_rag.documents.chunking import (
    DocumentChunk,
    chunk_document,
)
from knowledge_base_rag.documents.extraction import (
    DocumentExtractionError,
    ExtractedDocument,
    extract_docx,
    extract_pdf,
)
from knowledge_base_rag.documents.normalization import normalize_document
from knowledge_base_rag.embeddings.base import TokenCounter


async def process_document(
    content: bytes,
    filename: str,
    token_counter: TokenCounter,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> tuple[DocumentChunk, ...]:
    """Extract, normalize, and chunk a supported document."""

    extension = Path(filename).suffix.lower()

    extractors = {
        ".pdf": extract_pdf,
        ".docx": extract_docx,
    }

    extractor = extractors.get(extension)

    if extractor is None:
        raise DocumentExtractionError("Only PDF and DOCX files are supported.")

    extracted_document: ExtractedDocument = extractor(content)
    normalized_document = normalize_document(extracted_document)

    return await chunk_document(
        document=normalized_document,
        token_counter=token_counter,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
