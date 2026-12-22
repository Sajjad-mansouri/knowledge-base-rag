import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import SecretStr

from knowledge_base_rag.embeddings import gemini


class FakeGeminiClient:
    def __init__(
        self,
        response=None,
        error=None,
        token_response=None,
        token_error=None,
    ) -> None:
        self.aio = SimpleNamespace(
            models=SimpleNamespace(
                embed_content=AsyncMock(
                    return_value=response,
                    side_effect=error,
                ),
                count_tokens=AsyncMock(
                    return_value=token_response,
                    side_effect=token_error,
                ),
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

    embedding = asyncio.run(provider.embed_query("What is RAG?"))

    assert len(embedding) == gemini.EMBEDDING_DIMENSIONS

    config = client.aio.models.embed_content.await_args.kwargs["config"]
    assert config.task_type == "RETRIEVAL_QUERY"
    assert config.output_dimensionality == 1536


def test_embed_documents_returns_empty_list_without_api_call(
    fake_client,
) -> None:
    provider = gemini.GeminiEmbeddingProvider(api_key=SecretStr("test-api-key"))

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

    with pytest.raises(gemini.GeminiEmbeddingError):
        asyncio.run(provider.embed_query("test"))


def test_embed_query_rejects_empty_text(fake_client) -> None:
    provider = gemini.GeminiEmbeddingProvider(api_key=SecretStr("test-api-key"))

    with pytest.raises(ValueError, match="must not be empty"):
        asyncio.run(provider.embed_query("  "))


def test_gemini_api_errors_are_wrapped(monkeypatch) -> None:
    client = FakeGeminiClient(error=RuntimeError("API failure"))
    monkeypatch.setattr(gemini.genai, "Client", lambda **kwargs: client)

    provider = gemini.GeminiEmbeddingProvider(api_key=SecretStr("test-api-key"))

    with pytest.raises(gemini.GeminiEmbeddingError):
        asyncio.run(provider.embed_query("test"))


def test_close_closes_async_client(fake_client) -> None:
    provider = gemini.GeminiEmbeddingProvider(api_key=SecretStr("test-api-key"))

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


def test_count_tokens_returns_total_tokens(monkeypatch) -> None:
    response = SimpleNamespace(total_tokens=42)
    client = FakeGeminiClient(token_response=response)
    monkeypatch.setattr(gemini.genai, "Client", lambda **kwargs: client)

    provider = gemini.GeminiEmbeddingProvider(api_key=SecretStr("test-api-key"))

    result = asyncio.run(provider.count_tokens("What is RAG?"))

    assert result == 42
    client.aio.models.count_tokens.assert_awaited_once_with(
        model=gemini.MODEL_NAME,
        contents="What is RAG?",
    )


def test_count_tokens_rejects_empty_text(fake_client) -> None:
    provider = gemini.GeminiEmbeddingProvider(api_key=SecretStr("test-api-key"))

    with pytest.raises(ValueError, match="must not be empty"):
        asyncio.run(provider.count_tokens("  "))

    fake_client.aio.models.count_tokens.assert_not_awaited()


@pytest.mark.parametrize(
    "total_tokens",
    [None, -1, True, False, 42.0, "42"],
)
def test_count_tokens_rejects_invalid_count(
    monkeypatch,
    total_tokens,
) -> None:
    client = FakeGeminiClient(token_response=SimpleNamespace(total_tokens=total_tokens))
    monkeypatch.setattr(gemini.genai, "Client", lambda **kwargs: client)

    provider = gemini.GeminiEmbeddingProvider(api_key=SecretStr("test-api-key"))

    with pytest.raises(
        gemini.GeminiEmbeddingError,
        match="invalid token count",
    ):
        asyncio.run(provider.count_tokens("Some text"))


def test_count_tokens_wraps_api_errors(monkeypatch) -> None:
    client = FakeGeminiClient(token_error=RuntimeError("API failure"))
    monkeypatch.setattr(gemini.genai, "Client", lambda **kwargs: client)

    provider = gemini.GeminiEmbeddingProvider(api_key=SecretStr("test-api-key"))

    with pytest.raises(
        gemini.GeminiEmbeddingError,
        match="token counting request failed",
    ):
        asyncio.run(provider.count_tokens("Some text"))


@pytest.mark.parametrize(
    "operation",
    ["embed_documents", "embed_query", "count_tokens"],
)
@pytest.mark.asyncio
async def test_provider_propagates_cancellation(
    monkeypatch,
    operation: str,
) -> None:
    client = FakeGeminiClient(
        error=(
            asyncio.CancelledError()
            if operation in ("embed_documents", "embed_query")
            else None
        ),
        token_error=(asyncio.CancelledError() if operation == "count_tokens" else None),
    )
    monkeypatch.setattr(gemini.genai, "Client", lambda **kwargs: client)

    provider = gemini.GeminiEmbeddingProvider(api_key=SecretStr("test-api-key"))

    with pytest.raises(asyncio.CancelledError):
        if operation == "embed_documents":
            await provider.embed_documents(["Document"])
        elif operation == "embed_query":
            await provider.embed_query("Question")
        else:
            await provider.count_tokens("Text")
