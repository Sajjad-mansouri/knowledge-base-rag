from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from knowledge_base_rag.main import app


class FakeEmbeddingProvider:
    def __init__(self) -> None:
        self.close = AsyncMock()


def test_lifespan_creates_and_closes_embedding_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = FakeEmbeddingProvider()

    monkeypatch.setattr(
        "knowledge_base_rag.main.GeminiEmbeddingProvider",
        lambda: provider,
        raising=False,
    )

    with TestClient(app):
        assert app.state.embedding_provider is provider
        provider.close.assert_not_awaited()

    provider.close.assert_awaited_once()


def test_lifespan_does_not_start_when_provider_creation_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def create_provider() -> None:
        raise RuntimeError("Provider initialization failed.")

    monkeypatch.setattr(
        "knowledge_base_rag.main.GeminiEmbeddingProvider",
        create_provider,
        raising=False,
    )

    with pytest.raises(RuntimeError, match="Provider initialization failed"):
        with TestClient(app):
            pytest.fail("Application should not start.")
