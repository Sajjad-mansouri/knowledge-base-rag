from typing import Protocol


class GenerationProvider(Protocol):
    """Interface for generating responses from an LLM."""

    async def generate(
        self,
        *,
        system_instruction: str,
        prompt: str,
    ) -> str:
        """Generate a text response using the supplied instructions and prompt."""
        ...


class GenerationTokenCounter(Protocol):
    """Interface for counting tokens using the generation model."""

    async def count_tokens(
        self,
        *,
        system_instruction: str,
        prompt: str,
    ) -> int:
        """Count input tokens, including the system instruction."""
        ...
