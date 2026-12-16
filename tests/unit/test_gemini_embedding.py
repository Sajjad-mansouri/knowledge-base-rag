from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import SecretStr

from knowledge_base_rag.embeddings import gemini


class FakeGeminiClient:
    def __init__(self, response=None, error=None) -> None:
        self.aio = SimpleNamespace(
            models=SimpleNamespace(
                embed_content=AsyncMock(
                    return_value=response,
                    side_effect=error,
                )
            ),
            aclose=AsyncMock(),
        )


@pytest.fixture
def embedding_response():
    return SimpleNamespace(
        embeddings=[
            SimpleNamespace(values=[3.0, 4.0] + [0.0] * 1534),
            SimpleNamespace(values=[0.0, 2.0] + [0.0] * 1534),
        ]
    )


@pytest.fixture
def fake_client(monkeypatch, embedding_response):
    client = FakeGeminiClient(response=embedding_response)
    monkeypatch.setattr(gemini.genai, "Client", lambda **kwargs: client)
    return client


def test_embed_documents_normalizes_vectors(fake_client) -> None:
    provider = gemini.GeminiEmbeddingProvider(api_key=SecretStr("test-api-key"))

    import asyncio

    embeddings = asyncio.run(
        provider.embed_documents(["First document", "Second document"])
    )

    assert len(embeddings) == 2
    assert len(embeddings[0]) == gemini.EMBEDDING_DIMENSIONS
    assert embeddings[0][0] == pytest.approx(0.6)
    assert embeddings[0][1] == pytest.approx(0.8)
    assert embeddings[1][1] == pytest.approx(1.0)

    fake_client.aio.models.embed_content.assert_awaited_once()


def test_embed_query_uses_retrieval_query_task_type(
    monkeypatch,
) -> None:
    response = SimpleNamespace(
        embeddings=[SimpleNamespace(values=[3.0, 4.0] + [0.0] * 1534)]
    )
    client = FakeGeminiClient(response=response)
    monkeypatch.setattr(gemini.genai, "Client", lambda **kwargs: client)

    provider = gemini.GeminiEmbeddingProvider(api_key=SecretStr("test-api-key"))

    import asyncio

    embedding = asyncio.run(provider.embed_query("What is RAG?"))

    assert len(embedding) == gemini.EMBEDDING_DIMENSIONS

    config = client.aio.models.embed_content.await_args.kwargs["config"]
    assert config.task_type == "RETRIEVAL_QUERY"
    assert config.output_dimensionality == 1536


def test_embed_documents_returns_empty_list_without_api_call(
    fake_client,
) -> None:
    provider = gemini.GeminiEmbeddingProvider(api_key=SecretStr("test-api-key"))

    import asyncio

    assert asyncio.run(provider.embed_documents([])) == []

    fake_client.aio.models.embed_content.assert_not_awaited()


@pytest.mark.parametrize(
    "values",
    [
        None,
        [0.0] * 1536,
        [float("nan")] + [0.0] * 1535,
        [float("inf")] + [0.0] * 1535,
    ],
)
def test_invalid_embedding_vectors_are_rejected(
    monkeypatch,
    values,
) -> None:
    response = SimpleNamespace(embeddings=[SimpleNamespace(values=values)])
    client = FakeGeminiClient(response=response)
    monkeypatch.setattr(gemini.genai, "Client", lambda **kwargs: client)

    provider = gemini.GeminiEmbeddingProvider(api_key=SecretStr("test-api-key"))

    import asyncio

    with pytest.raises(gemini.GeminiEmbeddingError):
        asyncio.run(provider.embed_query("test"))


def test_embed_query_rejects_empty_text(fake_client) -> None:
    provider = gemini.GeminiEmbeddingProvider(api_key=SecretStr("test-api-key"))

    import asyncio

    with pytest.raises(ValueError, match="must not be empty"):
        asyncio.run(provider.embed_query("  "))


def test_gemini_api_errors_are_wrapped(monkeypatch) -> None:
    client = FakeGeminiClient(error=RuntimeError("API failure"))
    monkeypatch.setattr(gemini.genai, "Client", lambda **kwargs: client)

    provider = gemini.GeminiEmbeddingProvider(api_key=SecretStr("test-api-key"))

    import asyncio

    with pytest.raises(gemini.GeminiEmbeddingError):
        asyncio.run(provider.embed_query("test"))


def test_close_closes_async_client(fake_client) -> None:
    provider = gemini.GeminiEmbeddingProvider(api_key=SecretStr("test-api-key"))

    import asyncio

    asyncio.run(provider.close())

    fake_client.aio.aclose.assert_awaited_once()


def test_provider_requires_api_key(monkeypatch) -> None:
    monkeypatch.setattr(
        gemini,
        "get_settings",
        lambda: SimpleNamespace(gemini_api_key=None),
    )

    with pytest.raises(
        gemini.GeminiEmbeddingError,
        match="not configured",
    ):
        gemini.GeminiEmbeddingProvider()
