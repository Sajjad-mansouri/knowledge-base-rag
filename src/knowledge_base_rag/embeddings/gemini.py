import math
from collections.abc import Sequence

from google import genai
from google.genai import types
from pydantic import SecretStr

from knowledge_base_rag.core.config import get_settings
from knowledge_base_rag.embeddings.base import TokenCounter

MODEL_NAME = "gemini-embedding-001"
EMBEDDING_DIMENSIONS = 1536


class GeminiEmbeddingError(Exception):
    """Raised when Gemini embedding generation fails."""


class GeminiEmbeddingProvider(TokenCounter):
    """Generate normalized embeddings using the Gemini API."""

    def __init__(
        self,
        api_key: SecretStr | None = None,
    ) -> None:
        if api_key is None:
            api_key = get_settings().gemini_api_key

        if api_key is None or not api_key.get_secret_value().strip():
            raise GeminiEmbeddingError("Gemini API key is not configured.")

        self._client = genai.Client(
            api_key=api_key.get_secret_value(),
        )

    async def count_tokens(self, text: str) -> int:
        if not text.strip():
            raise ValueError("Text must not be empty.")

        try:
            response = await self._client.aio.models.count_tokens(
                model=MODEL_NAME,
                contents=text,
            )
        except Exception as exc:
            raise GeminiEmbeddingError("Gemini token counting request failed.") from exc

        if (
            not isinstance(response.total_tokens, int)
            or isinstance(response.total_tokens, bool)
            or response.total_tokens < 0
        ):
            raise GeminiEmbeddingError("Gemini returned an invalid token count.")

        return response.total_tokens

    async def embed_documents(
        self,
        texts: Sequence[str],
    ) -> list[list[float]]:
        if not texts:
            return []

        if any(not text.strip() for text in texts):
            raise ValueError("Document texts must not be empty.")

        return await self._embed(
            texts=texts,
            task_type="RETRIEVAL_DOCUMENT",
        )

    async def embed_query(
        self,
        text: str,
    ) -> list[float]:
        if not text.strip():
            raise ValueError("Query text must not be empty.")

        embeddings = await self._embed(
            texts=[text],
            task_type="RETRIEVAL_QUERY",
        )

        return embeddings[0]

    async def _embed(
        self,
        texts: Sequence[str],
        task_type: str,
    ) -> list[list[float]]:
        try:
            response = await self._client.aio.models.embed_content(
                model=MODEL_NAME,
                contents=list(texts),
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=EMBEDDING_DIMENSIONS,
                ),
            )
        except Exception as exc:
            raise GeminiEmbeddingError("Gemini embedding request failed.") from exc

        if response.embeddings is None:
            raise GeminiEmbeddingError("Gemini returned no embeddings.")

        if len(response.embeddings) != len(texts):
            raise GeminiEmbeddingError(
                "Gemini returned an unexpected number of embeddings."
            )

        results: list[list[float]] = []

        for embedding in response.embeddings:
            if embedding.values is None:
                raise GeminiEmbeddingError(
                    "Gemini returned an embedding without values."
                )

            if len(embedding.values) != EMBEDDING_DIMENSIONS:
                raise GeminiEmbeddingError(
                    "Gemini returned an embedding with invalid dimensions."
                )

            results.append(self._normalize(embedding.values))

        return results

    @staticmethod
    def _normalize(values: Sequence[float]) -> list[float]:
        if not all(math.isfinite(value) for value in values):
            raise GeminiEmbeddingError("Gemini returned an invalid embedding vector.")

        try:
            norm = math.hypot(*values)
        except (OverflowError, ValueError) as exc:
            raise GeminiEmbeddingError(
                "Gemini returned an invalid embedding vector."
            ) from exc

        if not math.isfinite(norm) or norm == 0:
            raise GeminiEmbeddingError("Gemini returned an invalid embedding vector.")

        return [value / norm for value in values]

    async def close(self) -> None:
        """Close the underlying asynchronous Gemini client."""
        await self._client.aio.aclose()
