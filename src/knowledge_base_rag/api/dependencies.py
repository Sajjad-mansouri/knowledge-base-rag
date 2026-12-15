from collections.abc import AsyncGenerator
from typing import Annotated

from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from knowledge_base_rag.core.database import get_db_session
from knowledge_base_rag.documents.service import DocumentService
from knowledge_base_rag.storage.local import LocalStorage


async def get_document_service(
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> AsyncGenerator[DocumentService, None]:
    yield DocumentService(
        session=session,
        storage=LocalStorage(),
    )
