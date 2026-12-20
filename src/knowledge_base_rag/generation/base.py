from typing import Protocol

from knowledge_base_rag.generation.schemas import GenerationResult


class GenerationProvider(Protocol):
    """Interface for generating structured responses from an LLM."""

    async def generate(
        self,
        *,
        system_instruction: str,
        prompt: str,
    ) -> GenerationResult:
        """Generate an answer and classify its behavior."""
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
