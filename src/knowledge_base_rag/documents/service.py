import asyncio
import hashlib
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncSession

from knowledge_base_rag.documents.validator import validate_document
from knowledge_base_rag.models.document import Document
from knowledge_base_rag.storage.base import Storage


class DocumentService:
    def __init__(
        self,
        session: AsyncSession,
        storage: Storage,
    ) -> None:
        self.session = session
        self.storage = storage

    async def upload_document(
        self,
        content: bytes,
        filename: str,
        content_type: str | None = None,
    ) -> Document:
        validate_document(
            content=content,
            filename=filename,
            content_type=content_type,
        )

        checksum = hashlib.sha256(content).hexdigest()
        file_path = await self.storage.save(content, filename)

        document = Document(
            filename=Path(filename).name,
            storage_path=str(file_path),
            file_type=Path(filename).suffix.lower().lstrip("."),
            file_size=len(content),
            checksum=checksum,
            status="uploaded",
        )

        try:
            self.session.add(document)
            await self.session.commit()
            await self.session.refresh(document)

        except asyncio.CancelledError:
            await self._cleanup_failed_upload(file_path)
            raise

        except Exception:
            await self._cleanup_failed_upload(file_path)
            raise

        return document

    async def _cleanup_failed_upload(self, file_path: Path) -> None:
        try:
            await self.session.rollback()
        except asyncio.CancelledError:
            pass
        except Exception:
            pass

        try:
            await self.storage.delete(file_path)
        except asyncio.CancelledError:
            pass
        except Exception:
            pass
