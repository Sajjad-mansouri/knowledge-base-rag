import hashlib
from pathlib import Path
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from evaluation.common.manifest import load_manifest, save_manifest
from knowledge_base_rag.documents.processing_service import (
    DocumentAIProvider,
    DocumentProcessingService,
)
from knowledge_base_rag.documents.service import DocumentService
from knowledge_base_rag.models.document import Document
from knowledge_base_rag.storage.local import LocalStorage

DOCUMENTS_DIRECTORY = Path(__file__).resolve().parents[1] / "datasets" / "documents"
EVALUATION_STORAGE_DIRECTORY = Path("storage/evaluation")
MANIFEST_PATH = EVALUATION_STORAGE_DIRECTORY / "manifest.json"
RESULTS_DIRECTORY = EVALUATION_STORAGE_DIRECTORY / "results"


class EvaluationDocumentError(RuntimeError):
    """Raised when an evaluation document fails integrity validation."""


def _validate_storage_path(document: Document, storage: LocalStorage) -> Path:
    """Validate that a document storage path belongs to evaluation storage."""

    path = Path(document.storage_path).resolve()

    try:
        path.relative_to(storage.root)
    except ValueError as exc:
        raise EvaluationDocumentError(
            f"Document {document.id} is outside evaluation storage."
        ) from exc

    return Path(document.storage_path)


async def _validate_existing_document(
    document: Document,
    filename: str,
    source_content: bytes,
    storage: LocalStorage,
) -> None:
    """Verify the database record and stored file against the source document."""

    expected_checksum = hashlib.sha256(source_content).hexdigest()

    if document.filename != filename:
        raise EvaluationDocumentError(
            f"Filename mismatch for evaluation document {document.id}."
        )

    if document.checksum != expected_checksum:
        raise EvaluationDocumentError(
            f"Source checksum mismatch for evaluation document {filename}."
        )

    storage_path = _validate_storage_path(document, storage)

    if not await storage.exists(storage_path):
        raise EvaluationDocumentError(
            f"Stored file is missing for evaluation document {filename}."
        )

    stored_content = await storage.read(storage_path)
    stored_checksum = hashlib.sha256(stored_content).hexdigest()

    if stored_checksum != expected_checksum:
        raise EvaluationDocumentError(
            f"Stored file checksum mismatch for evaluation document {filename}."
        )

    if document.status not in {"uploaded", "processing", "ready", "failed"}:
        raise EvaluationDocumentError(
            f"Invalid status for evaluation document {filename}."
        )

    if document.status == "processing":
        raise EvaluationDocumentError(
            f"Evaluation document {filename} is already processing."
        )


async def load_evaluation_documents(
    session: AsyncSession,
    storage: LocalStorage,
    embedding_provider: DocumentAIProvider,
) -> tuple[Document, ...]:
    """Upload and process evaluation documents idempotently."""

    document_paths = sorted(DOCUMENTS_DIRECTORY.glob("*.docx"))

    if not document_paths:
        raise EvaluationDocumentError(
            f"No evaluation DOCX documents found in {DOCUMENTS_DIRECTORY}."
        )

    source_documents = {path.name: path.read_bytes() for path in document_paths}

    manifest = load_manifest(MANIFEST_PATH)

    stale_filenames = set(manifest) - set(source_documents)

    if stale_filenames:
        raise EvaluationDocumentError(
            "Manifest references missing source documents: "
            + ", ".join(sorted(stale_filenames))
        )

    existing_documents: dict[UUID, Document] = {}

    if manifest:
        result = await session.execute(
            select(Document).where(Document.id.in_(manifest.values()))
        )
        existing_documents = {
            document.id: document for document in result.scalars().all()
        }

        if set(existing_documents) != set(manifest.values()):
            raise EvaluationDocumentError(
                "One or more manifest documents do not exist "
                "in the evaluation database."
            )

    documents_by_filename: dict[str, Document] = {}

    for filename, document_id in manifest.items():
        document = existing_documents[document_id]

        await _validate_existing_document(
            document=document,
            filename=filename,
            source_content=source_documents[filename],
            storage=storage,
        )

        documents_by_filename[filename] = document

    document_service = DocumentService(
        session=session,
        storage=storage,
    )
    processing_service = DocumentProcessingService(
        session=session,
        storage=storage,
        embedding_provider=embedding_provider,
    )

    for filename, content in source_documents.items():
        document = documents_by_filename.get(filename)

        if document is None:
            document = await document_service.upload_document(
                content=content,
                filename=filename,
                content_type=(
                    "application/vnd.openxmlformats-officedocument."
                    "wordprocessingml.document"
                ),
            )

            await _validate_existing_document(
                document=document,
                filename=filename,
                source_content=content,
                storage=storage,
            )

            manifest[filename] = document.id

            # Persist ownership before processing so a failed processing
            # attempt can be safely retried on the next run.
            save_manifest(MANIFEST_PATH, manifest)

        if document.status != "ready":
            document = await processing_service.process_document(document.id)

        documents_by_filename[filename] = document

    return tuple(documents_by_filename[filename] for filename in source_documents)
