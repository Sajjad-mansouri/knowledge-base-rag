import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import SecretStr

from evaluation.semantic import judge as semantic_answer_judge


class FakeGeminiClient:
    def __init__(self, response=None, error=None) -> None:
        self.aio = SimpleNamespace(
            models=SimpleNamespace(
                generate_content=AsyncMock(
                    return_value=response,
                    side_effect=error,
                ),
            ),
            aclose=AsyncMock(),
        )


@pytest.fixture
def settings(monkeypatch):
    configured_settings = SimpleNamespace(
        gemini_api_key=None,
        gemini_judge_model="gemini-3.5-flash-lite",
        gemini_judge_temperature=0.0,
        gemini_judge_max_output_tokens=4096,
    )
    monkeypatch.setattr(
        semantic_answer_judge,
        "get_settings",
        lambda: configured_settings,
    )
    return configured_settings


@pytest.fixture
def fake_client(monkeypatch):
    client = FakeGeminiClient(
        response=SimpleNamespace(
            text=(
                '{"fact_results": ['
                '{"fact_index": 0, "verdict": "supported", '
                '"reason": "The answer explains this concept."},'
                '{"fact_index": 1, "verdict": "not_supported", '
                '"reason": "The answer does not mention this fact."}'
                "]}"
            )
        )
    )
    monkeypatch.setattr(
        semantic_answer_judge.genai,
        "Client",
        lambda **kwargs: client,
    )
    return client


def test_evaluate_returns_fact_results_and_uses_config(
    fake_client,
    settings,
) -> None:
    judge = semantic_answer_judge.GeminiSemanticAnswerJudge(
        api_key=SecretStr("test-api-key"),
    )

    results = asyncio.run(
        judge.evaluate(
            question="What are the properties of ACID?",
            reference_answer="ACID consists of four properties.",
            answer="The answer explains atomicity.",
            required_facts=("Atomicity", "Consistency"),
        )
    )

    assert results == (
        semantic_answer_judge.SemanticFactResult(
            fact="Atomicity",
            verdict="supported",
            reason="The answer explains this concept.",
        ),
        semantic_answer_judge.SemanticFactResult(
            fact="Consistency",
            verdict="not_supported",
            reason="The answer does not mention this fact.",
        ),
    )

    call = fake_client.aio.models.generate_content.await_args
    assert call.kwargs["model"] == settings.gemini_judge_model

    config = call.kwargs["config"]
    assert config.temperature == settings.gemini_judge_temperature
    assert config.max_output_tokens == settings.gemini_judge_max_output_tokens
    assert config.response_mime_type == "application/json"


@pytest.mark.parametrize(
    "generated_text",
    [
        "not-json",
        "[]",
        '{"fact_results": []}',
        (
            '{"fact_results": ['
            '{"fact_index": 0, "verdict": "unknown", "reason": "Invalid."},'
            '{"fact_index": 1, "verdict": "not_supported", "reason": "Missing."}'
            "]}"
        ),
        (
            '{"fact_results": ['
            '{"fact_index": 0, "verdict": "supported", "reason": ""},'
            '{"fact_index": 1, "verdict": "not_supported", "reason": "Missing."}'
            "]}"
        ),
        (
            '{"fact_results": ['
            '{"fact_index": 0, "verdict": "supported", "reason": "Valid."},'
            '{"fact_index": 0, "verdict": "not_supported", "reason": "Duplicate."}'
            "]}"
        ),
        (
            '{"fact_results": ['
            '{"fact_index": 0, "verdict": "supported", "reason": "Valid."},'
            '{"fact_index": 2, "verdict": "not_supported", "reason": "Out of range."}'
            "]}"
        ),
        (
            '{"fact_results": ['
            '{"fact_index": 0, "verdict": "supported", "reason": "Valid.", '
            '"extra": true},'
            '{"fact_index": 1, "verdict": "not_supported", "reason": "Missing."}'
            "]}"
        ),
        (
            '{"fact_results": ['
            '{"fact_index": true, "verdict": "supported", "reason": "Invalid."},'
            '{"fact_index": 1, "verdict": "not_supported", "reason": "Missing."}'
            "]}"
        ),
    ],
)
def test_evaluate_rejects_invalid_structured_response(
    monkeypatch,
    generated_text,
) -> None:
    client = FakeGeminiClient(response=SimpleNamespace(text=generated_text))
    monkeypatch.setattr(
        semantic_answer_judge.genai,
        "Client",
        lambda **kwargs: client,
    )

    judge = semantic_answer_judge.GeminiSemanticAnswerJudge(
        api_key=SecretStr("test-api-key"),
    )

    with pytest.raises(
        semantic_answer_judge.SemanticAnswerJudgeError,
        match="invalid structured response",
    ):
        asyncio.run(
            judge.evaluate(
                question="Question",
                reference_answer="Reference answer",
                answer="Generated answer",
                required_facts=("Fact one", "Fact two"),
            )
        )


@pytest.mark.parametrize(
    ("question", "reference_answer", "answer", "required_facts"),
    [
        ("", "Reference", "Answer", ("Fact",)),
        ("Question", " ", "Answer", ("Fact",)),
        ("Question", "Reference", "", ("Fact",)),
        ("Question", "Reference", "Answer", ()),
    ],
)
def test_evaluate_rejects_empty_inputs(
    fake_client,
    question,
    reference_answer,
    answer,
    required_facts,
) -> None:
    judge = semantic_answer_judge.GeminiSemanticAnswerJudge(
        api_key=SecretStr("test-api-key"),
    )

    with pytest.raises(ValueError):
        asyncio.run(
            judge.evaluate(
                question=question,
                reference_answer=reference_answer,
                answer=answer,
                required_facts=required_facts,
            )
        )

    fake_client.aio.models.generate_content.assert_not_awaited()


def test_evaluate_rejects_empty_response(monkeypatch) -> None:
    client = FakeGeminiClient(response=SimpleNamespace(text=" "))
    monkeypatch.setattr(
        semantic_answer_judge.genai,
        "Client",
        lambda **kwargs: client,
    )

    judge = semantic_answer_judge.GeminiSemanticAnswerJudge(
        api_key=SecretStr("test-api-key"),
    )

    with pytest.raises(
        semantic_answer_judge.SemanticAnswerJudgeError,
        match="empty response",
    ):
        asyncio.run(
            judge.evaluate(
                question="Question",
                reference_answer="Reference",
                answer="Answer",
                required_facts=("Fact",),
            )
        )


def test_judge_requires_api_key(monkeypatch, settings) -> None:
    with pytest.raises(
        semantic_answer_judge.SemanticAnswerJudgeError,
        match="not configured",
    ):
        semantic_answer_judge.GeminiSemanticAnswerJudge()


def test_gemini_api_errors_are_wrapped(monkeypatch) -> None:
    client = FakeGeminiClient(error=RuntimeError("API failure"))
    monkeypatch.setattr(
        semantic_answer_judge.genai,
        "Client",
        lambda **kwargs: client,
    )

    judge = semantic_answer_judge.GeminiSemanticAnswerJudge(
        api_key=SecretStr("test-api-key"),
    )

    with pytest.raises(
        semantic_answer_judge.SemanticAnswerJudgeError,
        match="evaluation request failed",
    ):
        asyncio.run(
            judge.evaluate(
                question="Question",
                reference_answer="Reference",
                answer="Answer",
                required_facts=("Fact",),
            )
        )


def test_close_closes_async_client(fake_client) -> None:
    judge = semantic_answer_judge.GeminiSemanticAnswerJudge(
        api_key=SecretStr("test-api-key"),
    )

    asyncio.run(judge.close())

    fake_client.aio.aclose.assert_awaited_once()
