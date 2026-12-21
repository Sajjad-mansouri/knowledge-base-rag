from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy import URL
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from knowledge_base_rag.core.config import Settings

EVALUATION_DATABASE_NAME = "knowledge_base_eval"


def build_evaluation_database_url(settings: Settings) -> URL:
    """Build a database URL targeting only the evaluation database."""

    return URL.create(
        drivername="postgresql+asyncpg",
        username=settings.database_user,
        password=settings.database_password,
        host=settings.database_host,
        port=settings.database_port,
        database=EVALUATION_DATABASE_NAME,
    )


def validate_evaluation_database_url(url: URL) -> None:
    """Reject database URLs that do not target the evaluation database."""

    if url.database != EVALUATION_DATABASE_NAME:
        raise ValueError(
            f"Evaluation operations are restricted to {EVALUATION_DATABASE_NAME!r}."
        )


def create_evaluation_engine(settings: Settings) -> AsyncEngine:
    """Create an independent engine for evaluation operations."""

    database_url = build_evaluation_database_url(settings)
    validate_evaluation_database_url(database_url)

    return create_async_engine(
        database_url,
        pool_pre_ping=True,
    )


def create_evaluation_session_factory(
    engine: AsyncEngine,
) -> async_sessionmaker[AsyncSession]:
    """Create an independent session factory for evaluation operations."""

    return async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )


@asynccontextmanager
async def evaluation_session_factory(
    settings: Settings,
) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    """Provide an evaluation session factory and dispose its engine afterward."""

    engine = create_evaluation_engine(settings)

    try:
        yield create_evaluation_session_factory(engine)
    finally:
        await engine.dispose()
