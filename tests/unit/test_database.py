import asyncio
from unittest.mock import AsyncMock

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from knowledge_base_rag.core import database


def test_database_url_uses_asyncpg_driver() -> None:
    url = database.engine.url

    assert url.drivername == "postgresql+asyncpg"
    assert url.host == database.settings.database_host
    assert url.port == database.settings.database_port
    assert url.database == database.settings.database_name
    assert url.username == database.settings.database_user
    assert url.password is not None


def test_engine_uses_pre_ping() -> None:
    assert database.engine.pool._pre_ping is True


def test_session_factory_configuration() -> None:
    assert database.async_session_factory.kw["bind"] is database.engine
    assert database.async_session_factory.class_ is AsyncSession
    assert database.async_session_factory.kw["expire_on_commit"] is False


@pytest.mark.asyncio
async def test_get_db_session_closes_context(monkeypatch) -> None:
    mock_session = AsyncMock(spec=AsyncSession)

    class MockSessionContext:
        def __init__(self):
            self.exited = False

        async def __aenter__(self):
            return mock_session

        async def __aexit__(self, exc_type, exc_value, traceback):
            self.exited = True
            return None

    context = MockSessionContext()

    class MockSessionFactory:
        def __call__(self):
            return context

    monkeypatch.setattr(
        database,
        "async_session_factory",
        MockSessionFactory(),
    )

    session_generator = database.get_db_session()

    session = await anext(session_generator)

    assert session is mock_session
    assert context.exited is False

    await session_generator.aclose()

    assert context.exited is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("Database operation failed."),
        asyncio.CancelledError(),
    ],
)
async def test_get_db_session_exits_context_on_error(
    monkeypatch,
    error: Exception,
) -> None:
    mock_session = AsyncMock(spec=AsyncSession)

    class MockSessionContext:
        def __init__(self):
            self.exited = False
            self.exit_exception = None

        async def __aenter__(self):
            return mock_session

        async def __aexit__(self, exc_type, exc_value, traceback):
            self.exited = True
            self.exit_exception = exc_type
            return None

    context = MockSessionContext()

    class MockSessionFactory:
        def __call__(self):
            return context

    monkeypatch.setattr(
        database,
        "async_session_factory",
        MockSessionFactory(),
    )

    session_generator = database.get_db_session()
    await anext(session_generator)

    with pytest.raises(type(error)):
        await session_generator.athrow(error)

    assert context.exited is True
    assert context.exit_exception is type(error)
