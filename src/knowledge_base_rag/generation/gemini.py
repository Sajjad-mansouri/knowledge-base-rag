import json

from google import genai
from google.genai import types
from pydantic import SecretStr

from knowledge_base_rag.core.config import get_settings
from knowledge_base_rag.generation.base import (
    GenerationProvider,
    GenerationTokenCounter,
)
from knowledge_base_rag.generation.schemas import GenerationResult


class GeminiGenerationError(Exception):
    """Raised when Gemini generation fails."""


class GeminiGenerationProvider(GenerationProvider, GenerationTokenCounter):
    """Generate structured responses using the Gemini API."""

    def __init__(
        self,
        api_key: SecretStr | None = None,
        model: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> None:
        settings = get_settings()

        if api_key is None:
            api_key = settings.gemini_api_key

        if api_key is None or not api_key.get_secret_value().strip():
            raise GeminiGenerationError("Gemini API key is not configured.")

        self._model = model or settings.gemini_generation_model
        self._temperature = (
            temperature
            if temperature is not None
            else settings.gemini_generation_temperature
        )
        self._max_output_tokens = (
            max_output_tokens
            if max_output_tokens is not None
            else settings.gemini_generation_max_output_tokens
        )

        self._client = genai.Client(
            api_key=api_key.get_secret_value(),
        )

    async def generate(
        self,
        *,
        system_instruction: str,
        prompt: str,
    ) -> GenerationResult:
        if not system_instruction.strip():
            raise ValueError("System instruction must not be empty.")

        if not prompt.strip():
            raise ValueError("Prompt must not be empty.")

        try:
            response = await self._client.aio.models.generate_content(
                model=self._model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=self._temperature,
                    max_output_tokens=self._max_output_tokens,
                    response_mime_type="application/json",
                    response_json_schema={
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
                    },
                ),
            )
        except Exception as exc:
            raise GeminiGenerationError("Gemini generation request failed.") from exc

        generated_text = response.text

        if generated_text is None or not generated_text.strip():
            raise GeminiGenerationError("Gemini returned an empty response.")

        try:
            payload = json.loads(generated_text)

            if not isinstance(payload, dict):
                raise ValueError("Expected a JSON object.")

            answer = payload.get("answer")
            behavior = payload.get("behavior")

            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("Answer must be a non-empty string.")

            if not isinstance(behavior, str) or behavior not in (
                "answer",
                "abstain",
            ):
                raise ValueError("Invalid generation behavior.")

            if set(payload) != {"answer", "behavior"}:
                raise ValueError("Unexpected JSON fields.")

        except (json.JSONDecodeError, ValueError) as exc:
            raise GeminiGenerationError(
                "Gemini returned an invalid structured response."
            ) from exc

        return GenerationResult(answer=answer, behavior=behavior)

    async def count_tokens(
        self,
        *,
        system_instruction: str,
        prompt: str,
    ) -> int:
        if not system_instruction.strip():
            raise ValueError("System instruction must not be empty.")

        if not prompt.strip():
            raise ValueError("Prompt must not be empty.")

        try:
            response = await self._client.aio.models.count_tokens(
                model=self._model,
                contents=f"{system_instruction}\n\n{prompt}",
            )
        except Exception as exc:
            raise GeminiGenerationError(
                "Gemini token counting request failed."
            ) from exc

        total_tokens = response.total_tokens

        if (
            isinstance(total_tokens, bool)
            or not isinstance(total_tokens, int)
            or total_tokens < 0
        ):
            raise GeminiGenerationError("Gemini returned an invalid token count.")

        return total_tokens

    async def close(self) -> None:
        """Close the underlying asynchronous Gemini client."""
        await self._client.aio.aclose()
