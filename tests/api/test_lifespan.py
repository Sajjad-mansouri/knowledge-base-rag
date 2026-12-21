from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from knowledge_base_rag.main import app


class FakeEmbeddingProvider:
    def __init__(self) -> None:
        self.close = AsyncMock()


class FakeGenerationProvider:
    def __init__(self) -> None:
        self.close = AsyncMock()


def test_lifespan_creates_and_closes_both_providers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embedding_provider = FakeEmbeddingProvider()
    generation_provider = FakeGenerationProvider()

    monkeypatch.setattr(
        "knowledge_base_rag.main.GeminiEmbeddingProvider",
        lambda: embedding_provider,
    )
    monkeypatch.setattr(
        "knowledge_base_rag.main.GeminiGenerationProvider",
        lambda: generation_provider,
    )

    with TestClient(app):
        assert app.state.embedding_provider is embedding_provider
        assert app.state.generation_provider is generation_provider

        embedding_provider.close.assert_not_awaited()
        generation_provider.close.assert_not_awaited()

    generation_provider.close.assert_awaited_once()
    embedding_provider.close.assert_awaited_once()


def test_lifespan_closes_embedding_provider_when_generation_creation_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embedding_provider = FakeEmbeddingProvider()

    def create_generation_provider() -> None:
        raise RuntimeError("Generation provider initialization failed.")

    monkeypatch.setattr(
        "knowledge_base_rag.main.GeminiEmbeddingProvider",
        lambda: embedding_provider,
    )
    monkeypatch.setattr(
        "knowledge_base_rag.main.GeminiGenerationProvider",
        create_generation_provider,
    )

    with pytest.raises(
        RuntimeError,
        match="Generation provider initialization failed",
    ):
        with TestClient(app):
            pytest.fail("Application should not start.")

    embedding_provider.close.assert_awaited_once()


def test_lifespan_does_not_start_when_embedding_creation_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def create_embedding_provider() -> None:
        raise RuntimeError("Embedding provider initialization failed.")

    monkeypatch.setattr(
        "knowledge_base_rag.main.GeminiEmbeddingProvider",
        create_embedding_provider,
    )

    with pytest.raises(
        RuntimeError,
        match="Embedding provider initialization failed",
    ):
        with TestClient(app):
            pytest.fail("Application should not start.")


def test_lifespan_closes_embedding_when_generation_close_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embedding_provider = FakeEmbeddingProvider()
    generation_provider = FakeGenerationProvider()

    generation_provider.close.side_effect = RuntimeError(
        "Generation provider shutdown failed."
    )

    monkeypatch.setattr(
        "knowledge_base_rag.main.GeminiEmbeddingProvider",
        lambda: embedding_provider,
    )
    monkeypatch.setattr(
        "knowledge_base_rag.main.GeminiGenerationProvider",
        lambda: generation_provider,
    )

    with pytest.raises(
        RuntimeError,
        match="Generation provider shutdown failed",
    ):
        with TestClient(app):
            pass

    generation_provider.close.assert_awaited_once()
    embedding_provider.close.assert_awaited_once()
