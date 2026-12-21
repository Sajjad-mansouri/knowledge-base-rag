import hashlib
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from evaluation.common import loader
from evaluation.common.loader import (
    EvaluationDocumentError,
    load_evaluation_documents,
)


@pytest.fixture
def storage(tmp_path):
    return loader.LocalStorage(root=tmp_path / "evaluation")


@pytest.fixture
def source_documents(tmp_path, monkeypatch):
    directory = tmp_path / "documents"
    directory.mkdir()

    documents = {
        "database_transactions.docx": b"database content",
        "distributed_systems.docx": b"distributed content",
    }

    for filename, content in documents.items():
        (directory / filename).write_bytes(content)

    monkeypatch.setattr(loader, "DOCUMENTS_DIRECTORY", directory)
    monkeypatch.setattr(
        loader,
        "MANIFEST_PATH",
        tmp_path / "evaluation" / "manifest.json",
    )

    return documents


def make_document(filename, content, storage_path, status="uploaded"):
    document = MagicMock()
    document.id = uuid4()
    document.filename = filename
    document.checksum = hashlib.sha256(content).hexdigest()
    document.storage_path = str(storage_path)
    document.status = status
    return document


@pytest.mark.asyncio
async def test_loader_uploads_and_processes_new_documents(
    tmp_path,
    monkeypatch,
    storage,
    source_documents,
):
    session = AsyncMock()
    provider = MagicMock()

    uploaded_documents = []

    async def upload_document(content, filename, content_type):
        path = await storage.save(content, filename)
        document = make_document(filename, content, path)
        uploaded_documents.append(document)
        return document

    async def process_document(document_id):
        document = next(item for item in uploaded_documents if item.id == document_id)
        document.status = "ready"
        return document

    document_service = MagicMock()
    document_service.upload_document = AsyncMock(side_effect=upload_document)

    processing_service = MagicMock()
    processing_service.process_document = AsyncMock(side_effect=process_document)

    monkeypatch.setattr(
        loader,
        "DocumentService",
        MagicMock(return_value=document_service),
    )
    monkeypatch.setattr(
        loader,
        "DocumentProcessingService",
        MagicMock(return_value=processing_service),
    )

    documents = await load_evaluation_documents(
        session=session,
        storage=storage,
        embedding_provider=provider,
    )

    assert len(documents) == len(source_documents)
    assert all(document.status == "ready" for document in documents)

    assert document_service.upload_document.await_count == 2
    assert processing_service.process_document.await_count == 2

    assert loader.MANIFEST_PATH.is_file()


@pytest.mark.asyncio
async def test_loader_rejects_missing_source_documents_in_manifest(
    tmp_path,
    monkeypatch,
    storage,
    source_documents,
):
    from evaluation.common.manifest import save_manifest

    save_manifest(
        loader.MANIFEST_PATH,
        {"removed_document.docx": uuid4()},
    )

    with pytest.raises(
        EvaluationDocumentError,
        match="Manifest references missing source documents",
    ):
        await load_evaluation_documents(
            session=AsyncMock(),
            storage=storage,
            embedding_provider=MagicMock(),
        )


@pytest.mark.asyncio
async def test_loader_rejects_empty_dataset(
    tmp_path,
    monkeypatch,
    storage,
):
    directory = tmp_path / "empty"
    directory.mkdir()

    monkeypatch.setattr(loader, "DOCUMENTS_DIRECTORY", directory)

    with pytest.raises(
        EvaluationDocumentError,
        match="No evaluation DOCX documents found",
    ):
        await load_evaluation_documents(
            session=AsyncMock(),
            storage=storage,
            embedding_provider=MagicMock(),
        )


@pytest.mark.asyncio
async def test_loader_reuses_ready_documents_without_uploading_again(
    tmp_path,
    monkeypatch,
    storage,
    source_documents,
):
    from evaluation.common.manifest import save_manifest

    documents = {}
    manifest = {}

    for filename, content in source_documents.items():
        path = await storage.save(content, filename)
        document = make_document(
            filename,
            content,
            path,
            status="ready",
        )
        documents[filename] = document
        manifest[filename] = document.id

    save_manifest(loader.MANIFEST_PATH, manifest)

    session = AsyncMock()
    result = MagicMock()
    result.scalars.return_value.all.return_value = list(documents.values())
    session.execute.return_value = result

    document_service = MagicMock()
    processing_service = MagicMock()

    monkeypatch.setattr(
        loader,
        "DocumentService",
        MagicMock(return_value=document_service),
    )
    monkeypatch.setattr(
        loader,
        "DocumentProcessingService",
        MagicMock(return_value=processing_service),
    )

    loaded_documents = await load_evaluation_documents(
        session=session,
        storage=storage,
        embedding_provider=MagicMock(),
    )

    assert loaded_documents == tuple(documents.values())
    document_service.upload_document.assert_not_called()
    processing_service.process_document.assert_not_called()


@pytest.mark.asyncio
async def test_loader_rejects_changed_source_document(
    tmp_path,
    monkeypatch,
    storage,
    source_documents,
):
    from evaluation.common.manifest import save_manifest

    filename = "database_transactions.docx"
    original_content = source_documents[filename]

    path = await storage.save(original_content, filename)
    document = make_document(filename, original_content, path, status="ready")

    save_manifest(
        loader.MANIFEST_PATH,
        {filename: document.id},
    )

    (loader.DOCUMENTS_DIRECTORY / filename).write_bytes(b"modified document content")

    result = MagicMock()
    result.scalars.return_value.all.return_value = [document]

    session = AsyncMock()
    session.execute.return_value = result

    with pytest.raises(
        EvaluationDocumentError,
        match="Source checksum mismatch",
    ):
        await load_evaluation_documents(
            session=session,
            storage=storage,
            embedding_provider=MagicMock(),
        )


@pytest.mark.asyncio
async def test_loader_rejects_corrupted_stored_document(
    tmp_path,
    monkeypatch,
    storage,
    source_documents,
):
    from evaluation.common.manifest import save_manifest

    filename = "database_transactions.docx"
    content = source_documents[filename]

    path = await storage.save(content, filename)
    document = make_document(filename, content, path, status="ready")

    save_manifest(
        loader.MANIFEST_PATH,
        {filename: document.id},
    )

    path.write_bytes(b"corrupted content")

    result = MagicMock()
    result.scalars.return_value.all.return_value = [document]

    session = AsyncMock()
    session.execute.return_value = result

    with pytest.raises(
        EvaluationDocumentError,
        match="Stored file checksum mismatch",
    ):
        await load_evaluation_documents(
            session=session,
            storage=storage,
            embedding_provider=MagicMock(),
        )


@pytest.mark.asyncio
async def test_loader_rejects_document_already_processing(
    tmp_path,
    monkeypatch,
    storage,
    source_documents,
):
    from evaluation.common.manifest import save_manifest

    filename = "database_transactions.docx"
    content = source_documents[filename]

    path = await storage.save(content, filename)
    document = make_document(
        filename,
        content,
        path,
        status="processing",
    )

    save_manifest(
        loader.MANIFEST_PATH,
        {filename: document.id},
    )

    result = MagicMock()
    result.scalars.return_value.all.return_value = [document]

    session = AsyncMock()
    session.execute.return_value = result

    with pytest.raises(
        EvaluationDocumentError,
        match="already processing",
    ):
        await load_evaluation_documents(
            session=session,
            storage=storage,
            embedding_provider=MagicMock(),
        )


@pytest.mark.asyncio
async def test_loader_reprocesses_failed_document_without_uploading(
    tmp_path,
    monkeypatch,
    storage,
    source_documents,
):
    from evaluation.common.manifest import save_manifest

    filename = "database_transactions.docx"
    content = source_documents[filename]
    (loader.DOCUMENTS_DIRECTORY / "distributed_systems.docx").unlink()

    path = await storage.save(content, filename)
    document = make_document(
        filename,
        content,
        path,
        status="failed",
    )

    save_manifest(
        loader.MANIFEST_PATH,
        {filename: document.id},
    )

    result = MagicMock()
    result.scalars.return_value.all.return_value = [document]

    session = AsyncMock()
    session.execute.return_value = result

    document_service = MagicMock()
    processing_service = MagicMock()

    async def process_document(document_id):
        assert document_id == document.id
        document.status = "ready"
        return document

    processing_service.process_document = AsyncMock(side_effect=process_document)

    monkeypatch.setattr(
        loader,
        "DocumentService",
        MagicMock(return_value=document_service),
    )
    monkeypatch.setattr(
        loader,
        "DocumentProcessingService",
        MagicMock(return_value=processing_service),
    )

    loaded_documents = await load_evaluation_documents(
        session=session,
        storage=storage,
        embedding_provider=MagicMock(),
    )

    assert loaded_documents[0] is document
    assert loaded_documents[0].status == "ready"
    document_service.upload_document.assert_not_called()
    processing_service.process_document.assert_awaited_once_with(document.id)


@pytest.mark.asyncio
async def test_loader_rejects_manifest_document_missing_from_database(
    tmp_path,
    monkeypatch,
    storage,
    source_documents,
):
    from evaluation.common.manifest import save_manifest

    filename = "database_transactions.docx"
    save_manifest(
        loader.MANIFEST_PATH,
        {filename: uuid4()},
    )

    result = MagicMock()
    result.scalars.return_value.all.return_value = []

    session = AsyncMock()
    session.execute.return_value = result

    document_service = MagicMock()

    monkeypatch.setattr(
        loader,
        "DocumentService",
        MagicMock(return_value=document_service),
    )

    with pytest.raises(
        EvaluationDocumentError,
        match="do not exist in the evaluation database",
    ):
        await load_evaluation_documents(
            session=session,
            storage=storage,
            embedding_provider=MagicMock(),
        )

    document_service.upload_document.assert_not_called()


@pytest.mark.asyncio
async def test_loader_rejects_document_outside_evaluation_storage(
    tmp_path,
    monkeypatch,
    storage,
    source_documents,
):
    from evaluation.common.manifest import save_manifest

    filename = "database_transactions.docx"
    content = source_documents[filename]

    outside_storage = loader.LocalStorage(root=tmp_path / "outside")
    path = await outside_storage.save(content, filename)

    document = make_document(filename, content, path, status="ready")

    save_manifest(
        loader.MANIFEST_PATH,
        {filename: document.id},
    )

    result = MagicMock()
    result.scalars.return_value.all.return_value = [document]

    session = AsyncMock()
    session.execute.return_value = result

    with pytest.raises(
        EvaluationDocumentError,
        match="outside evaluation storage",
    ):
        await load_evaluation_documents(
            session=session,
            storage=storage,
            embedding_provider=MagicMock(),
        )


@pytest.mark.asyncio
async def test_loader_does_not_process_document_when_manifest_save_fails(
    tmp_path,
    monkeypatch,
    storage,
    source_documents,
):
    filename = "database_transactions.docx"
    content = source_documents[filename]
    (loader.DOCUMENTS_DIRECTORY / "distributed_systems.docx").unlink()

    path = await storage.save(content, filename)
    document = make_document(filename, content, path)

    document_service = MagicMock()
    document_service.upload_document = AsyncMock(return_value=document)

    processing_service = MagicMock()
    processing_service.process_document = AsyncMock()

    monkeypatch.setattr(
        loader,
        "DocumentService",
        MagicMock(return_value=document_service),
    )
    monkeypatch.setattr(
        loader,
        "DocumentProcessingService",
        MagicMock(return_value=processing_service),
    )
    monkeypatch.setattr(
        loader,
        "save_manifest",
        MagicMock(side_effect=OSError("Disk write failed")),
    )

    with pytest.raises(OSError, match="Disk write failed"):
        await load_evaluation_documents(
            session=AsyncMock(),
            storage=storage,
            embedding_provider=MagicMock(),
        )

    document_service.upload_document.assert_awaited_once()
    processing_service.process_document.assert_not_awaited()


@pytest.mark.asyncio
async def test_loader_reprocesses_uploaded_document_without_uploading(
    tmp_path,
    monkeypatch,
    storage,
    source_documents,
):
    from evaluation.common.manifest import save_manifest

    filename = "database_transactions.docx"
    content = source_documents[filename]
    (loader.DOCUMENTS_DIRECTORY / "distributed_systems.docx").unlink()

    path = await storage.save(content, filename)
    document = make_document(
        filename,
        content,
        path,
        status="uploaded",
    )

    save_manifest(
        loader.MANIFEST_PATH,
        {filename: document.id},
    )

    result = MagicMock()
    result.scalars.return_value.all.return_value = [document]

    session = AsyncMock()
    session.execute.return_value = result

    document_service = MagicMock()
    processing_service = MagicMock()

    async def process_document(document_id):
        assert document_id == document.id
        document.status = "ready"
        return document

    processing_service.process_document = AsyncMock(side_effect=process_document)

    monkeypatch.setattr(
        loader,
        "DocumentService",
        MagicMock(return_value=document_service),
    )
    monkeypatch.setattr(
        loader,
        "DocumentProcessingService",
        MagicMock(return_value=processing_service),
    )

    loaded_documents = await load_evaluation_documents(
        session=session,
        storage=storage,
        embedding_provider=MagicMock(),
    )

    assert loaded_documents[0] is document
    assert loaded_documents[0].status == "ready"
    document_service.upload_document.assert_not_called()
    processing_service.process_document.assert_awaited_once_with(document.id)
