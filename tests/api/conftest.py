from unittest.mock import AsyncMock

import pytest


class FakeEmbeddingProvider:
    def __init__(self) -> None:
        self.close = AsyncMock()


class FakeGenerationProvider:
    def __init__(self) -> None:
        self.close = AsyncMock()


@pytest.fixture(autouse=True)
def mock_gemini_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "knowledge_base_rag.main.GeminiEmbeddingProvider",
        FakeEmbeddingProvider,
    )
    monkeypatch.setattr(
        "knowledge_base_rag.main.GeminiGenerationProvider",
        FakeGenerationProvider,
    )
