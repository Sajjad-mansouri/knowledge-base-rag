from pathlib import Path
from typing import Protocol


class Storage(Protocol):
    async def save(self, content: bytes, filename: str) -> Path:
        """Save file content and return its storage path."""
        ...

    async def delete(self, path: Path) -> None:
        """Delete a stored file."""
        ...

    async def exists(self, path: Path) -> bool:
        """Check whether a stored file exists."""
        ...

    async def read(self, path: Path) -> bytes:
        """Read a stored file."""
        ...
