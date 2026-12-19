import asyncio
from logging.config import fileConfig

from alembic import context
from sqlalchemy.engine import Connection, make_url
from sqlalchemy.ext.asyncio import create_async_engine

from knowledge_base_rag.core.base import Base
from knowledge_base_rag.core.database import database_url, engine
from knowledge_base_rag.models.chunk import Chunk  # noqa: F401
from knowledge_base_rag.models.conversation import Conversation  # noqa: F401
from knowledge_base_rag.models.conversation_document import ConversationDocument  # noqa: F401
from knowledge_base_rag.models.document import Document  # noqa: F401
from knowledge_base_rag.models.message import Message  # noqa: F401

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)


target_metadata = Base.metadata


def get_migration_database_url():
    """Return an explicitly supplied migration URL or the default URL."""

    supplied_url = context.get_x_argument(as_dictionary=True).get("database_url")

    if supplied_url is None:
        return database_url

    parsed_url = make_url(supplied_url)

    if parsed_url.database != "knowledge_base_eval":
        raise ValueError(
            "Custom migration URLs must target the knowledge_base_eval database."
        )

    return parsed_url


def run_migrations_offline() -> None:
    context.configure(
        url=get_migration_database_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
    )

    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    supplied_url = context.get_x_argument(as_dictionary=True).get("database_url")

    if supplied_url is None:
        async with engine.connect() as connection:
            await connection.run_sync(do_run_migrations)
        await engine.dispose()
        return

    migration_url = get_migration_database_url()
    migration_engine = create_async_engine(
        migration_url,
        pool_pre_ping=True,
    )

    try:
        async with migration_engine.connect() as connection:
            await connection.run_sync(do_run_migrations)
    finally:
        await migration_engine.dispose()


def run_migrations_online() -> None:
    asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
