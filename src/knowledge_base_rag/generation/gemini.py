from google import genai
from google.genai import types
from pydantic import SecretStr

from knowledge_base_rag.core.config import get_settings
from knowledge_base_rag.generation.base import (
    GenerationProvider,
    GenerationTokenCounter,
)


class GeminiGenerationError(Exception):
    """Raised when Gemini text generation fails."""


class GeminiGenerationProvider(GenerationProvider, GenerationTokenCounter):
    """Generate text responses using the Gemini API."""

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
    ) -> str:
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
                ),
            )
        except Exception as exc:
            raise GeminiGenerationError("Gemini generation request failed.") from exc

        generated_text = response.text

        if generated_text is None or not generated_text.strip():
            raise GeminiGenerationError("Gemini returned an empty response.")

        return generated_text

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
                contents=prompt,
                config=types.CountTokensConfig(
                    system_instruction=system_instruction,
                ),
            )
        except Exception as exc:
            raise GeminiGenerationError(
                "Gemini token counting request failed."
            ) from exc

        if response.total_tokens is None:
            raise GeminiGenerationError("Gemini returned an invalid token count.")

        return response.total_tokens

    async def close(self) -> None:
        """Close the underlying asynchronous Gemini client."""
        await self._client.aio.aclose()
