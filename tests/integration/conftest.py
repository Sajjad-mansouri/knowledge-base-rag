from collections.abc import AsyncGenerator

import pytest
from sqlalchemy import URL
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.pool import NullPool

from knowledge_base_rag.core.config import Settings


@pytest.fixture
async def db_session() -> AsyncGenerator[AsyncSession, None]:
    settings = Settings(_env_file=".env.test")

    test_database_url = URL.create(
        drivername="postgresql+asyncpg",
        username=settings.database_user,
        password=settings.database_password,
        host=settings.database_host,
        port=settings.database_port,
        database=settings.database_name,
    )

    if test_database_url.database != "knowledge_base_test":
        pytest.fail("Integration tests must use the knowledge_base_test database.")

    test_engine = create_async_engine(
        test_database_url,
        poolclass=NullPool,
    )

    try:
        async with test_engine.connect() as connection:
            transaction = await connection.begin()

            session = AsyncSession(
                bind=connection,
                expire_on_commit=False,
                join_transaction_mode="create_savepoint",
            )

            try:
                yield session
            finally:
                try:
                    await session.close()
                finally:
                    await transaction.rollback()
    finally:
        await test_engine.dispose()
