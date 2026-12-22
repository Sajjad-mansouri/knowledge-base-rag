import asyncio
import uuid
from pathlib import Path

from knowledge_base_rag.core.config import get_settings


class LocalStorage:
    def __init__(self, root: Path | None = None) -> None:
        self.root = (root or get_settings().storage_root).resolve()

    async def save(self, content: bytes, filename: str) -> Path:
        suffix = Path(filename).suffix.lower()
        stored_filename = f"{uuid.uuid4().hex}{suffix}"
        destination = self.root / stored_filename

        save_task = asyncio.create_task(
            asyncio.to_thread(self._save_file, destination, content)
        )

        try:
            await asyncio.shield(save_task)
        except asyncio.CancelledError:
            try:
                await save_task
            except Exception:
                pass
            finally:
                try:
                    await asyncio.to_thread(
                        self._delete_file,
                        destination,
                    )
                except Exception:
                    pass
            raise

        return destination

    async def read(self, path: Path) -> bytes:
        safe_path = self._resolve_storage_path(path)
        return await asyncio.to_thread(safe_path.read_bytes)

    async def delete(self, path: Path) -> None:
        safe_path = self._resolve_storage_path(path)
        await asyncio.to_thread(self._delete_file, safe_path)

    async def exists(self, path: Path) -> bool:
        safe_path = self._resolve_storage_path(path)
        return await asyncio.to_thread(safe_path.is_file)

    def _resolve_storage_path(self, path: Path) -> Path:
        resolved_path = path.resolve()

        try:
            resolved_path.relative_to(self.root)
        except ValueError:
            raise ValueError("File path is outside the storage root.") from None

        return resolved_path

    def _save_file(self, destination: Path, content: bytes) -> None:
        self.root.mkdir(parents=True, exist_ok=True)

        try:
            destination.write_bytes(content)
        except Exception:
            try:
                destination.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    @staticmethod
    def _delete_file(path: Path) -> None:
        path.unlink(missing_ok=True)
