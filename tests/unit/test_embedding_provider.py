from collections.abc import Sequence

from knowledge_base_rag.embeddings.base import (
    EmbeddingProvider,
    TokenCounter,
)


class FakeEmbeddingProvider:
    async def embed_documents(
        self,
        texts: Sequence[str],
    ) -> list[list[float]]:
        return [[0.1, 0.2] for _ in texts]

    async def embed_query(
        self,
        text: str,
    ) -> list[float]:
        return [0.1, 0.2]


class FakeTokenCounter:
    async def count_tokens(self, text: str) -> int:
        return len(text.split())


def test_fake_provider_implements_embedding_protocol() -> None:
    provider: EmbeddingProvider = FakeEmbeddingProvider()

    assert provider is not None


def test_fake_counter_implements_token_counter_protocol() -> None:
    counter: TokenCounter = FakeTokenCounter()

    assert counter is not None
