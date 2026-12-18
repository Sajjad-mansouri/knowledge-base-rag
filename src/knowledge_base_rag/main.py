from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from knowledge_base_rag.api.v1.conversations import router as conversations_router
from knowledge_base_rag.api.v1.documents import router as documents_router
from knowledge_base_rag.core.config import get_settings
from knowledge_base_rag.embeddings.gemini import GeminiEmbeddingProvider
from knowledge_base_rag.generation.gemini import GeminiGenerationProvider

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    embedding_provider = GeminiEmbeddingProvider()

    try:
        generation_provider = GeminiGenerationProvider()
    except Exception:
        await embedding_provider.close()
        raise

    app.state.embedding_provider = embedding_provider
    app.state.generation_provider = generation_provider

    try:
        yield
    finally:
        try:
            await generation_provider.close()
        finally:
            await embedding_provider.close()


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

app.include_router(
    conversations_router,
    prefix="/api/v1",
)


@app.get("/health", tags=["Health"])
async def health_check() -> dict[str, str]:
    return {"status": "ok"}
