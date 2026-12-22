import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
from sqlalchemy import URL

from evaluation.common import database
from knowledge_base_rag.core.config import Settings


@pytest.fixture
def settings() -> Settings:
    return Settings(
        database_host="127.0.0.1",
        database_port=5432,
        database_name="knowledge_base",
        database_user="rag_user",
        database_password="test-password",
    )


def test_build_evaluation_database_url(settings: Settings) -> None:
    url = database.build_evaluation_database_url(settings)

    assert url.drivername == "postgresql+asyncpg"
    assert url.username == "rag_user"
    assert url.password == "test-password"
    assert url.host == "127.0.0.1"
    assert url.port == 5432
    assert url.database == "knowledge_base_eval"


def test_validate_evaluation_database_url_accepts_evaluation_database() -> None:
    url = URL.create(
        drivername="postgresql+asyncpg",
        database="knowledge_base_eval",
    )

    database.validate_evaluation_database_url(url)


@pytest.mark.parametrize(
    "database_name",
    [
        "knowledge_base",
        "knowledge_base_test",
        "postgres",
        "",
    ],
)
def test_validate_evaluation_database_url_rejects_other_databases(
    database_name: str,
) -> None:
    url = URL.create(
        drivername="postgresql+asyncpg",
        database=database_name,
    )

    with pytest.raises(ValueError, match="knowledge_base_eval"):
        database.validate_evaluation_database_url(url)


def test_create_evaluation_engine_uses_independent_engine(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_engine = Mock()
    create_engine_mock = Mock(return_value=expected_engine)

    monkeypatch.setattr(
        database,
        "create_async_engine",
        create_engine_mock,
    )

    engine = database.create_evaluation_engine(settings)

    assert engine is expected_engine

    create_engine_mock.assert_called_once()

    url = create_engine_mock.call_args.args[0]

    assert url.database == "knowledge_base_eval"
    assert create_engine_mock.call_args.kwargs == {
        "pool_pre_ping": True,
    }


def test_create_evaluation_session_factory() -> None:
    engine = Mock()

    session_factory = database.create_evaluation_session_factory(engine)

    assert session_factory.kw["bind"] is engine
    assert session_factory.class_ is database.AsyncSession
    assert session_factory.kw["expire_on_commit"] is False


@pytest.mark.asyncio
async def test_evaluation_session_factory_disposes_engine(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = Mock()
    engine.dispose = AsyncMock()

    monkeypatch.setattr(
        database,
        "create_evaluation_engine",
        Mock(return_value=engine),
    )

    async with database.evaluation_session_factory(settings) as session_factory:
        assert session_factory.kw["bind"] is engine

    engine.dispose.assert_awaited_once()


@pytest.mark.asyncio
async def test_evaluation_session_factory_disposes_engine_on_exception(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = Mock()
    engine.dispose = AsyncMock()

    monkeypatch.setattr(
        database,
        "create_evaluation_engine",
        Mock(return_value=engine),
    )

    with pytest.raises(RuntimeError, match="Evaluation failed"):
        async with database.evaluation_session_factory(settings):
            raise RuntimeError("Evaluation failed")

    engine.dispose.assert_awaited_once()


@pytest.mark.asyncio
async def test_evaluation_session_factory_disposes_engine_on_cancellation(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = Mock()
    engine.dispose = AsyncMock()

    monkeypatch.setattr(
        database,
        "create_evaluation_engine",
        Mock(return_value=engine),
    )

    with pytest.raises(asyncio.CancelledError):
        async with database.evaluation_session_factory(settings):
            raise asyncio.CancelledError

    engine.dispose.assert_awaited_once()
