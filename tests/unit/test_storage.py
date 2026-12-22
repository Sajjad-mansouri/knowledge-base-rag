import asyncio
import threading
from pathlib import Path

import pytest

from knowledge_base_rag.storage.local import LocalStorage


@pytest.fixture
def storage(tmp_path: Path) -> LocalStorage:
    return LocalStorage(root=tmp_path / "storage")


@pytest.mark.asyncio
async def test_save_creates_file_with_random_filename(
    storage: LocalStorage,
) -> None:
    content = b"test document content"

    first_path = await storage.save(content, "document.pdf")
    second_path = await storage.save(content, "document.pdf")

    assert first_path.is_file()
    assert first_path.read_bytes() == content
    assert first_path.parent == storage.root
    assert first_path.suffix == ".pdf"

    assert second_path.is_file()
    assert second_path != first_path
    assert first_path.name != "document.pdf"


@pytest.mark.asyncio
async def test_save_creates_storage_directory(
    storage: LocalStorage,
) -> None:
    assert not storage.root.exists()

    path = await storage.save(b"content", "document.docx")

    assert storage.root.is_dir()
    assert path.is_file()


@pytest.mark.asyncio
async def test_exists_returns_correct_result(
    storage: LocalStorage,
) -> None:
    path = await storage.save(b"content", "document.pdf")

    assert await storage.exists(path) is True
    assert await storage.exists(storage.root / "missing.pdf") is False


@pytest.mark.asyncio
async def test_delete_removes_file(
    storage: LocalStorage,
) -> None:
    path = await storage.save(b"content", "document.pdf")

    await storage.delete(path)

    assert not path.exists()


@pytest.mark.asyncio
async def test_delete_missing_file_does_not_raise(
    storage: LocalStorage,
) -> None:
    missing_path = storage.root / "missing.pdf"

    await storage.delete(missing_path)


@pytest.mark.asyncio
async def test_delete_rejects_path_outside_storage_root(
    storage: LocalStorage,
    tmp_path: Path,
) -> None:
    external_file = tmp_path / "external.txt"
    external_file.write_text("important data")

    with pytest.raises(ValueError, match="outside the storage root"):
        await storage.delete(external_file)

    assert external_file.is_file()


@pytest.mark.asyncio
async def test_exists_rejects_path_outside_storage_root(
    storage: LocalStorage,
    tmp_path: Path,
) -> None:
    external_file = tmp_path / "external.txt"
    external_file.write_text("important data")

    with pytest.raises(ValueError, match="outside the storage root"):
        await storage.exists(external_file)


@pytest.mark.asyncio
async def test_read_returns_file_content(
    storage: LocalStorage,
) -> None:
    content = b"test document content"
    path = await storage.save(content, "document.pdf")

    result = await storage.read(path)

    assert result == content


@pytest.mark.asyncio
async def test_read_missing_file_raises_file_not_found(
    storage: LocalStorage,
) -> None:
    missing_path = storage.root / "missing.pdf"

    with pytest.raises(FileNotFoundError):
        await storage.read(missing_path)


@pytest.mark.asyncio
async def test_read_rejects_path_outside_storage_root(
    storage: LocalStorage,
    tmp_path: Path,
) -> None:
    external_file = tmp_path / "external.txt"
    external_file.write_bytes(b"important data")

    with pytest.raises(ValueError, match="outside the storage root"):
        await storage.read(external_file)

    assert external_file.is_file()


@pytest.mark.asyncio
async def test_save_removes_file_when_cancelled_during_write(
    storage: LocalStorage,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    content = b"test document content"
    write_started = threading.Event()
    write_finished = threading.Event()
    allow_write = threading.Event()

    def blocking_save(destination: Path, file_content: bytes) -> None:
        write_started.set()

        try:
            allow_write.wait(timeout=5)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(file_content)
        finally:
            write_finished.set()

    monkeypatch.setattr(storage, "_save_file", blocking_save)

    task = asyncio.create_task(
        storage.save(content, "document.pdf"),
    )

    try:
        assert await asyncio.to_thread(write_started.wait, 5)

        task.cancel()
        await asyncio.sleep(0)
    finally:
        allow_write.set()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert await asyncio.to_thread(write_finished.wait, 5)
    assert list(storage.root.iterdir()) == []


@pytest.mark.asyncio
async def test_save_preserves_cancellation_when_cleanup_fails(
    storage: LocalStorage,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_started = threading.Event()
    allow_write = threading.Event()

    def blocking_save(destination: Path, content: bytes) -> None:
        write_started.set()
        allow_write.wait(timeout=5)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)

    def failing_delete(path: Path) -> None:
        raise OSError("Cleanup failed.")

    monkeypatch.setattr(storage, "_save_file", blocking_save)
    monkeypatch.setattr(storage, "_delete_file", failing_delete)

    task = asyncio.create_task(storage.save(b"content", "document.pdf"))

    try:
        assert await asyncio.to_thread(write_started.wait, 5)
        task.cancel()
        await asyncio.sleep(0)
    finally:
        allow_write.set()

    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_save_removes_partial_file_when_write_fails(
    storage: LocalStorage,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing_write(path: Path, content: bytes) -> int:
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("wb") as file:
            file.write(content[:3])

        raise OSError("Write failed.")

    monkeypatch.setattr(Path, "write_bytes", failing_write)

    with pytest.raises(OSError, match="Write failed"):
        await storage.save(b"document content", "document.pdf")

    assert list(storage.root.iterdir()) == []
