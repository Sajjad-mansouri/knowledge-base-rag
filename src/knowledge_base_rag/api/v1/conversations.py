from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status

from knowledge_base_rag.api.dependencies import (
    get_conversation_application_service,
    get_conversation_service,
    get_message_service,
)
from knowledge_base_rag.conversations.application_service import (
    ConversationApplicationService,
)
from knowledge_base_rag.conversations.message_service import MessageService
from knowledge_base_rag.conversations.schemas import (
    ConversationChatResponse,
    ConversationCreate,
    ConversationDocumentAttach,
    ConversationDocumentResponse,
    ConversationResponse,
    ConversationUpdate,
    MessageCreate,
    MessageResponse,
)
from knowledge_base_rag.conversations.service import (
    ConversationDocumentNotFoundError,
    ConversationNotFoundError,
    ConversationService,
    DocumentNotFoundError,
)
from knowledge_base_rag.generation.service import RAGError

router = APIRouter(prefix="/conversations", tags=["Conversations"])


@router.post(
    "",
    response_model=ConversationResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_conversation(
    payload: ConversationCreate,
    service: Annotated[
        ConversationService,
        Depends(get_conversation_service),
    ],
) -> ConversationResponse:
    conversation = await service.create_conversation(title=payload.title)

    return ConversationResponse.model_validate(conversation)


@router.get(
    "",
    response_model=list[ConversationResponse],
    status_code=status.HTTP_200_OK,
)
async def list_conversations(
    service: Annotated[
        ConversationService,
        Depends(get_conversation_service),
    ],
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> list[ConversationResponse]:
    conversations = await service.list_conversations(
        limit=limit,
        offset=offset,
    )

    return [
        ConversationResponse.model_validate(conversation)
        for conversation in conversations
    ]


@router.get(
    "/{conversation_id}",
    response_model=ConversationResponse,
    status_code=status.HTTP_200_OK,
)
async def get_conversation(
    conversation_id: UUID,
    service: Annotated[
        ConversationService,
        Depends(get_conversation_service),
    ],
) -> ConversationResponse:
    try:
        conversation = await service.get_conversation(conversation_id)
    except ConversationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        ) from exc

    return ConversationResponse.model_validate(conversation)


@router.patch(
    "/{conversation_id}",
    response_model=ConversationResponse,
    status_code=status.HTTP_200_OK,
)
async def update_conversation(
    conversation_id: UUID,
    payload: ConversationUpdate,
    service: Annotated[
        ConversationService,
        Depends(get_conversation_service),
    ],
) -> ConversationResponse:
    try:
        conversation = await service.update_conversation(
            conversation_id=conversation_id,
            title=payload.title,
        )
    except ConversationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        ) from exc

    return ConversationResponse.model_validate(conversation)


@router.post(
    "/{conversation_id}/documents",
    response_model=ConversationDocumentResponse,
    status_code=status.HTTP_200_OK,
)
async def attach_document(
    conversation_id: UUID,
    payload: ConversationDocumentAttach,
    response: Response,
    service: Annotated[
        ConversationService,
        Depends(get_conversation_service),
    ],
) -> ConversationDocumentResponse:
    try:
        result = await service.attach_document(
            conversation_id=conversation_id,
            document_id=payload.document_id,
        )
    except ConversationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        ) from exc
    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        ) from exc

    response.status_code = (
        status.HTTP_201_CREATED if result.created else status.HTTP_200_OK
    )

    return ConversationDocumentResponse.model_validate(result.document)


@router.get(
    "/{conversation_id}/documents",
    response_model=list[ConversationDocumentResponse],
    status_code=status.HTTP_200_OK,
)
async def list_conversation_documents(
    conversation_id: UUID,
    service: Annotated[
        ConversationService,
        Depends(get_conversation_service),
    ],
) -> list[ConversationDocumentResponse]:
    try:
        documents = await service.list_documents(conversation_id)
    except ConversationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        ) from exc

    return [
        ConversationDocumentResponse.model_validate(document) for document in documents
    ]


@router.delete(
    "/{conversation_id}/documents/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def detach_document(
    conversation_id: UUID,
    document_id: UUID,
    service: Annotated[
        ConversationService,
        Depends(get_conversation_service),
    ],
) -> None:
    try:
        await service.detach_document(
            conversation_id=conversation_id,
            document_id=document_id,
        )
    except ConversationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        ) from exc
    except ConversationDocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document is not attached to this conversation.",
        ) from exc


@router.post(
    "/{conversation_id}/messages",
    response_model=MessageResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_message(
    conversation_id: UUID,
    payload: MessageCreate,
    service: Annotated[
        MessageService,
        Depends(get_message_service),
    ],
) -> MessageResponse:
    try:
        message = await service.create_user_message(
            conversation_id=conversation_id,
            content=payload.content,
        )
    except ConversationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        ) from exc

    return MessageResponse.model_validate(message)


@router.get(
    "/{conversation_id}/messages",
    response_model=list[MessageResponse],
    status_code=status.HTTP_200_OK,
)
async def list_messages(
    conversation_id: UUID,
    service: Annotated[
        MessageService,
        Depends(get_message_service),
    ],
) -> list[MessageResponse]:
    try:
        messages = await service.list_messages(conversation_id)
    except ConversationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        ) from exc

    return [MessageResponse.model_validate(message) for message in messages]


@router.post(
    "/{conversation_id}/chat",
    response_model=ConversationChatResponse,
    status_code=status.HTTP_200_OK,
)
async def chat(
    conversation_id: UUID,
    payload: MessageCreate,
    service: Annotated[
        ConversationApplicationService,
        Depends(get_conversation_application_service),
    ],
) -> ConversationChatResponse:
    try:
        result = await service.answer(
            conversation_id=conversation_id,
            question=payload.content,
        )
    except ConversationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        ) from exc
    except RAGError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The AI service is temporarily unavailable.",
        ) from exc

    return ConversationChatResponse(
        message=MessageResponse.model_validate(result.message),
        sources=result.sources,
    )
