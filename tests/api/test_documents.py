from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from knowledge_base_rag.api.dependencies import get_document_service
from knowledge_base_rag.documents.service import DocumentService
from knowledge_base_rag.documents.validator import (
    InvalidDocumentError,
    UnsupportedDocumentTypeError,
)
from knowledge_base_rag.main import app


@pytest.fixture
def document_service() -> AsyncMock:
    return AsyncMock(spec=DocumentService)


@pytest.fixture
def client(document_service: AsyncMock):
    async def override_document_service() -> AsyncMock:
        return document_service

    app.dependency_overrides[get_document_service] = override_document_service

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.pop(get_document_service, None)


@pytest.fixture
def valid_document() -> SimpleNamespace:
    return SimpleNamespace(
        id="d8f6c7d2-8e5a-4f3d-9c2a-1b7e6f5a4d3c",
        filename="sample.pdf",
        file_type="pdf",
        file_size=1024,
        status="uploaded",
        created_at=datetime.now(UTC),
        storage_path="/internal/storage/sample.pdf",
        checksum="internal-checksum",
    )


@pytest.mark.parametrize(
    ("filename", "content_type"),
    [
        ("sample.pdf", "application/pdf"),
        (
            "sample.docx",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ),
    ],
)
def test_upload_document_returns_created(
    client: TestClient,
    document_service: AsyncMock,
    valid_document: SimpleNamespace,
    filename: str,
    content_type: str,
) -> None:
    document_service.upload_document.return_value = valid_document

    response = client.post(
        "/api/v1/documents",
        files={"file": (filename, b"document-content", content_type)},
    )

    assert response.status_code == 201
    assert response.json()["id"] == str(valid_document.id)
    assert response.json()["filename"] == valid_document.filename
    assert response.json()["file_type"] == valid_document.file_type
    assert response.json()["file_size"] == valid_document.file_size
    assert response.json()["status"] == valid_document.status

    assert "storage_path" not in response.json()
    assert "checksum" not in response.json()

    document_service.upload_document.assert_awaited_once()


def test_upload_document_rejects_invalid_document(
    client: TestClient,
    document_service: AsyncMock,
) -> None:
    document_service.upload_document.side_effect = InvalidDocumentError(
        "The uploaded document is invalid."
    )

    response = client.post(
        "/api/v1/documents",
        files={"file": ("sample.pdf", b"invalid-content", "application/pdf")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "The uploaded document is invalid."


def test_upload_document_rejects_unsupported_document_type(
    client: TestClient,
    document_service: AsyncMock,
) -> None:
    document_service.upload_document.side_effect = UnsupportedDocumentTypeError(
        "Only PDF and DOCX files are supported."
    )

    response = client.post(
        "/api/v1/documents",
        files={"file": ("sample.txt", b"text-content", "text/plain")},
    )

    assert response.status_code == 415


def test_upload_document_rejects_too_large_file(
    client: TestClient,
    document_service: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from knowledge_base_rag.api.v1 import documents as documents_api

    monkeypatch.setattr(
        documents_api,
        "get_settings",
        lambda: SimpleNamespace(max_upload_size_bytes=10),
    )

    response = client.post(
        "/api/v1/documents",
        files={"file": ("sample.pdf", b"x" * 11, "application/pdf")},
    )

    assert response.status_code == 413
    document_service.upload_document.assert_not_awaited()


def test_upload_document_rejects_missing_file(
    client: TestClient,
) -> None:
    response = client.post("/api/v1/documents")

    assert response.status_code == 422
