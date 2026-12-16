from collections.abc import AsyncGenerator

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.pool import NullPool

from knowledge_base_rag.core.database import database_url


@pytest.fixture
async def db_session() -> AsyncGenerator[AsyncSession, None]:
    if database_url.database != "knowledge_base_test":
        pytest.fail("Integration tests must use the knowledge_base_test database.")

    test_engine = create_async_engine(
        database_url,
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
