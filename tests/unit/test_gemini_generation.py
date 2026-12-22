import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import SecretStr

from knowledge_base_rag.generation import gemini


class FakeGeminiClient:
    def __init__(
        self,
        response=None,
        error=None,
        count_tokens_response=None,
        count_tokens_error=None,
    ) -> None:
        self.aio = SimpleNamespace(
            models=SimpleNamespace(
                generate_content=AsyncMock(
                    return_value=response,
                    side_effect=error,
                ),
                count_tokens=AsyncMock(
                    return_value=count_tokens_response,
                    side_effect=count_tokens_error,
                ),
            ),
            aclose=AsyncMock(),
        )


@pytest.fixture
def fake_client(monkeypatch):
    client = FakeGeminiClient(
        response=SimpleNamespace(
            text='{"answer": "Generated answer.", "behavior": "answer"}'
        )
    )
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

    assert result == gemini.GenerationResult(
        answer="Generated answer.",
        behavior="answer",
    )

    call = fake_client.aio.models.generate_content.await_args
    assert call.kwargs["model"] == settings.gemini_generation_model
    assert call.kwargs["contents"] == "What is RAG?"

    config = call.kwargs["config"]
    assert config.system_instruction == "Answer using the supplied context."
    assert config.temperature == 0.2
    assert config.max_output_tokens == 2048

    assert config.response_mime_type == "application/json"
    assert config.response_json_schema == {
        "type": "object",
        "properties": {
            "answer": {"type": "string"},
            "behavior": {
                "type": "string",
                "enum": ["answer", "abstain"],
            },
        },
        "required": ["answer", "behavior"],
        "additionalProperties": False,
    }


def test_generate_returns_abstention_behavior(monkeypatch) -> None:
    client = FakeGeminiClient(
        response=SimpleNamespace(
            text='{"answer": "Insufficient information.", "behavior": "abstain"}'
        )
    )
    monkeypatch.setattr(gemini.genai, "Client", lambda **kwargs: client)

    provider = gemini.GeminiGenerationProvider(api_key=SecretStr("test-api-key"))

    result = asyncio.run(
        provider.generate(
            system_instruction="Follow the context.",
            prompt="Question",
        )
    )

    assert result == gemini.GenerationResult(
        answer="Insufficient information.",
        behavior="abstain",
    )


@pytest.mark.parametrize(
    "generated_text",
    [
        "not-json",
        "[]",
        '{"answer": "Generated answer."}',
        '{"answer": "Generated answer.", "behavior": "unknown"}',
        '{"answer": "", "behavior": "answer"}',
        '{"answer": "Generated answer.", "behavior": "answer", "extra": true}',
    ],
)
def test_generate_rejects_invalid_structured_response(
    monkeypatch,
    generated_text,
) -> None:
    client = FakeGeminiClient(response=SimpleNamespace(text=generated_text))
    monkeypatch.setattr(gemini.genai, "Client", lambda **kwargs: client)

    provider = gemini.GeminiGenerationProvider(api_key=SecretStr("test-api-key"))

    with pytest.raises(
        gemini.GeminiGenerationError,
        match="invalid structured response",
    ):
        asyncio.run(
            provider.generate(
                system_instruction="Follow the context.",
                prompt="Question",
            )
        )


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


def test_count_tokens_returns_count_and_includes_system_instruction(
    monkeypatch,
    settings,
) -> None:
    client = FakeGeminiClient(count_tokens_response=SimpleNamespace(total_tokens=125))
    monkeypatch.setattr(gemini.genai, "Client", lambda **kwargs: client)

    provider = gemini.GeminiGenerationProvider(api_key=SecretStr("test-api-key"))

    result = asyncio.run(
        provider.count_tokens(
            system_instruction="Answer using the supplied context.",
            prompt="What is RAG?",
        )
    )

    assert result == 125

    call = client.aio.models.count_tokens.await_args
    assert call.kwargs["model"] == settings.gemini_generation_model
    assert call.kwargs["contents"] == (
        "Answer using the supplied context.\n\nWhat is RAG?"
    )
    assert "config" not in call.kwargs


@pytest.mark.parametrize(
    ("system_instruction", "prompt"),
    [
        ("", "Question"),
        ("   ", "Question"),
        ("Instruction", ""),
        ("Instruction", "   "),
    ],
)
def test_count_tokens_rejects_empty_inputs(
    fake_client,
    system_instruction,
    prompt,
) -> None:
    provider = gemini.GeminiGenerationProvider(api_key=SecretStr("test-api-key"))

    with pytest.raises(ValueError, match="must not be empty"):
        asyncio.run(
            provider.count_tokens(
                system_instruction=system_instruction,
                prompt=prompt,
            )
        )

    fake_client.aio.models.count_tokens.assert_not_awaited()


def test_gemini_token_counting_errors_are_wrapped(monkeypatch) -> None:
    client = FakeGeminiClient(count_tokens_error=RuntimeError("API failure"))
    monkeypatch.setattr(gemini.genai, "Client", lambda **kwargs: client)

    provider = gemini.GeminiGenerationProvider(api_key=SecretStr("test-api-key"))

    with pytest.raises(
        gemini.GeminiGenerationError,
        match="token counting request failed",
    ):
        asyncio.run(
            provider.count_tokens(
                system_instruction="Follow the context.",
                prompt="Question",
            )
        )


def test_count_tokens_rejects_missing_token_count(monkeypatch) -> None:
    client = FakeGeminiClient(count_tokens_response=SimpleNamespace(total_tokens=None))
    monkeypatch.setattr(gemini.genai, "Client", lambda **kwargs: client)

    provider = gemini.GeminiGenerationProvider(api_key=SecretStr("test-api-key"))

    with pytest.raises(
        gemini.GeminiGenerationError,
        match="invalid token count",
    ):
        asyncio.run(
            provider.count_tokens(
                system_instruction="Follow the context.",
                prompt="Question",
            )
        )


@pytest.mark.parametrize(
    "total_tokens",
    [
        -1,
        -100,
        1.5,
        "125",
        True,
        False,
    ],
)
def test_count_tokens_rejects_invalid_token_count(
    monkeypatch,
    total_tokens,
) -> None:
    client = FakeGeminiClient(
        count_tokens_response=SimpleNamespace(total_tokens=total_tokens)
    )
    monkeypatch.setattr(gemini.genai, "Client", lambda **kwargs: client)

    provider = gemini.GeminiGenerationProvider(api_key=SecretStr("test-api-key"))

    with pytest.raises(
        gemini.GeminiGenerationError,
        match="invalid token count",
    ):
        asyncio.run(
            provider.count_tokens(
                system_instruction="Follow the context.",
                prompt="Question",
            )
        )


@pytest.mark.parametrize(
    "operation",
    ["generate", "count_tokens"],
)
def test_provider_propagates_cancellation(monkeypatch, operation) -> None:
    client = FakeGeminiClient(
        error=asyncio.CancelledError() if operation == "generate" else None,
        count_tokens_error=(
            asyncio.CancelledError() if operation == "count_tokens" else None
        ),
    )
    monkeypatch.setattr(gemini.genai, "Client", lambda **kwargs: client)

    provider = gemini.GeminiGenerationProvider(api_key=SecretStr("test-api-key"))

    with pytest.raises(asyncio.CancelledError):
        if operation == "generate":
            asyncio.run(
                provider.generate(
                    system_instruction="Follow the context.",
                    prompt="Question",
                )
            )
        else:
            asyncio.run(
                provider.count_tokens(
                    system_instruction="Follow the context.",
                    prompt="Question",
                )
            )
