from collections.abc import Sequence

from knowledge_base_rag.embeddings.base import EmbeddingProvider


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


def test_fake_provider_implements_embedding_protocol() -> None:
    provider: EmbeddingProvider = FakeEmbeddingProvider()

    assert provider is not None
