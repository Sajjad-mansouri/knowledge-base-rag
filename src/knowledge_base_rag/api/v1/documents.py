from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from knowledge_base_rag.api.dependencies import (
    get_document_processing_service,
    get_document_service,
)
from knowledge_base_rag.core.config import get_settings
from knowledge_base_rag.documents.processing_service import (
    DocumentNotFoundError,
    DocumentProcessingConflictError,
    DocumentProcessingError,
    DocumentProcessingService,
)
from knowledge_base_rag.documents.schemas import DocumentResponse
from knowledge_base_rag.documents.service import DocumentService
from knowledge_base_rag.documents.validator import (
    DocumentTooLargeError,
    InvalidDocumentError,
    UnsupportedDocumentTypeError,
)

router = APIRouter(prefix="/documents", tags=["Documents"])


@router.post(
    "",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    file: Annotated[UploadFile, File()],
    service: Annotated[DocumentService, Depends(get_document_service)],
) -> DocumentResponse:
    max_size = get_settings().max_upload_size_bytes

    content = await file.read(max_size + 1)

    if len(content) > max_size:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="The uploaded file exceeds the maximum allowed size.",
        )

    try:
        document = await service.upload_document(
            content=content,
            filename=file.filename or "",
            content_type=file.content_type,
        )

    except DocumentTooLargeError as exc:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=str(exc),
        ) from exc

    except UnsupportedDocumentTypeError as exc:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=str(exc),
        ) from exc

    except InvalidDocumentError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    return DocumentResponse.model_validate(document)


@router.post(
    "/{document_id}/process",
    response_model=DocumentResponse,
    status_code=status.HTTP_200_OK,
)
async def process_document(
    document_id: UUID,
    service: Annotated[
        DocumentProcessingService,
        Depends(get_document_processing_service),
    ],
) -> DocumentResponse:
    try:
        document = await service.process_document(document_id)

    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        ) from exc

    except DocumentProcessingConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Document cannot be processed in its current state.",
        ) from exc

    except DocumentProcessingError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Document processing failed.",
        ) from exc

    return DocumentResponse.model_validate(document)
