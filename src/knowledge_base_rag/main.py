from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from knowledge_base_rag.api.v1.documents import router as documents_router
from knowledge_base_rag.core.config import get_settings
from knowledge_base_rag.embeddings.gemini import GeminiEmbeddingProvider

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    provider = GeminiEmbeddingProvider()
    app.state.embedding_provider = provider

    try:
        yield
    finally:
        await provider.close()


app = FastAPI(
    title=settings.app_name,
    description=settings.app_description,
    version=settings.app_version,
    debug=settings.debug,
    lifespan=lifespan,
)

app.include_router(
    documents_router,
    prefix="/api/v1",
)


@app.get("/health", tags=["Health"])
async def health_check() -> dict[str, str]:
    return {"status": "ok"}
