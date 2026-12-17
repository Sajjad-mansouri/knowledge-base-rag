import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import SecretStr

from knowledge_base_rag.generation import gemini


class FakeGeminiClient:
    def __init__(self, response=None, error=None) -> None:
        self.aio = SimpleNamespace(
            models=SimpleNamespace(
                generate_content=AsyncMock(
                    return_value=response,
                    side_effect=error,
                )
            ),
            aclose=AsyncMock(),
        )


@pytest.fixture
def fake_client(monkeypatch):
    client = FakeGeminiClient(response=SimpleNamespace(text="Generated answer."))
    monkeypatch.setattr(gemini.genai, "Client", lambda **kwargs: client)
    return client


@pytest.fixture
def settings(monkeypatch):
    configured_settings = SimpleNamespace(
        gemini_api_key=None,
        gemini_generation_model="gemini-test-model",
        gemini_generation_temperature=0.2,
        gemini_generation_max_output_tokens=2048,
    )
    monkeypatch.setattr(
        gemini,
        "get_settings",
        lambda: configured_settings,
    )
    return configured_settings


def test_generate_returns_response_and_uses_config(
    fake_client,
    settings,
) -> None:
    provider = gemini.GeminiGenerationProvider(api_key=SecretStr("test-api-key"))

    result = asyncio.run(
        provider.generate(
            system_instruction="Answer using the supplied context.",
            prompt="What is RAG?",
        )
    )

    assert result == "Generated answer."

    call = fake_client.aio.models.generate_content.await_args
    assert call.kwargs["model"] == settings.gemini_generation_model
    assert call.kwargs["contents"] == "What is RAG?"

    config = call.kwargs["config"]
    assert config.system_instruction == "Answer using the supplied context."
    assert config.temperature == 0.2
    assert config.max_output_tokens == 2048


@pytest.mark.parametrize(
    ("system_instruction", "prompt"),
    [
        ("", "Question"),
        ("   ", "Question"),
        ("Instruction", ""),
        ("Instruction", "   "),
    ],
)
def test_generate_rejects_empty_inputs(
    fake_client,
    system_instruction,
    prompt,
) -> None:
    provider = gemini.GeminiGenerationProvider(api_key=SecretStr("test-api-key"))

    with pytest.raises(ValueError, match="must not be empty"):
        asyncio.run(
            provider.generate(
                system_instruction=system_instruction,
                prompt=prompt,
            )
        )

    fake_client.aio.models.generate_content.assert_not_awaited()


@pytest.mark.parametrize("generated_text", [None, "", "   "])
def test_generate_rejects_empty_response(
    monkeypatch,
    generated_text,
) -> None:
    client = FakeGeminiClient(response=SimpleNamespace(text=generated_text))
    monkeypatch.setattr(gemini.genai, "Client", lambda **kwargs: client)

    provider = gemini.GeminiGenerationProvider(api_key=SecretStr("test-api-key"))

    with pytest.raises(
        gemini.GeminiGenerationError,
        match="empty response",
    ):
        asyncio.run(
            provider.generate(
                system_instruction="Follow the context.",
                prompt="Question",
            )
        )


def test_gemini_api_errors_are_wrapped(monkeypatch) -> None:
    client = FakeGeminiClient(error=RuntimeError("API failure"))
    monkeypatch.setattr(gemini.genai, "Client", lambda **kwargs: client)

    provider = gemini.GeminiGenerationProvider(api_key=SecretStr("test-api-key"))

    with pytest.raises(
        gemini.GeminiGenerationError,
        match="generation request failed",
    ):
        asyncio.run(
            provider.generate(
                system_instruction="Follow the context.",
                prompt="Question",
            )
        )


def test_provider_requires_api_key(monkeypatch, settings) -> None:
    with pytest.raises(
        gemini.GeminiGenerationError,
        match="not configured",
    ):
        gemini.GeminiGenerationProvider()


def test_close_closes_async_client(fake_client) -> None:
    provider = gemini.GeminiGenerationProvider(api_key=SecretStr("test-api-key"))

    asyncio.run(provider.close())

    fake_client.aio.aclose.assert_awaited_once()
