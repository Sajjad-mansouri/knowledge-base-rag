import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession


@pytest.mark.asyncio
async def test_database_connection_and_transaction_rollback(
    db_session: AsyncSession,
) -> None:
    result = await db_session.execute(text("SELECT current_database(), current_user"))

    database_name, database_user = result.one()

    assert database_name == "knowledge_base_test"
    assert database_user == "rag_user"

    await db_session.execute(
        text("CREATE TABLE integration_test_rollback (id INTEGER PRIMARY KEY)")
    )
    await db_session.execute(
        text("INSERT INTO integration_test_rollback (id) VALUES (1)")
    )
    await db_session.flush()

    await db_session.rollback()

    result = await db_session.execute(
        text(
            """
            SELECT EXISTS (
                SELECT 1
                FROM information_schema.tables
                WHERE table_name = 'integration_test_rollback'
            )
            """
        )
    )

    assert result.scalar_one() is False
