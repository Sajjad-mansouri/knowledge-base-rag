from fastapi import FastAPI, Request

from knowledge_base_rag.api.dependencies import get_embedding_provider


class FakeEmbeddingProvider:
    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return []

    async def embed_query(self, text: str) -> list[float]:
        return []


def test_get_embedding_provider_returns_application_instance() -> None:
    app = FastAPI()
    provider = FakeEmbeddingProvider()
    app.state.embedding_provider = provider

    request = Request({"type": "http", "app": app})

    result = get_embedding_provider(request)

    assert result is provider
