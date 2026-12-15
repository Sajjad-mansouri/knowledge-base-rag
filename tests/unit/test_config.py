from pathlib import Path

import pytest
from pydantic import ValidationError

from knowledge_base_rag.core.config import Settings


def test_settings_use_default_values(monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_PASSWORD", "test-password")

    settings = Settings(_env_file=None)

    assert settings.app_name == "Knowledge Base RAG API"
    assert settings.app_version == "0.1.0"
    assert settings.environment == "development"
    assert settings.debug is False

    assert settings.database_host == "127.0.0.1"
    assert settings.database_port == 5432
    assert settings.database_name == "knowledge_base"
    assert settings.database_user == "rag_user"

    assert settings.storage_root == Path("storage")


def test_settings_load_environment_variables(monkeypatch) -> None:
    monkeypatch.setenv("APP_NAME", "Test RAG API")
    monkeypatch.setenv("ENVIRONMENT", "testing")
    monkeypatch.setenv("DEBUG", "true")

    monkeypatch.setenv("DATABASE_HOST", "localhost")
    monkeypatch.setenv("DATABASE_PORT", "5433")
    monkeypatch.setenv("DATABASE_NAME", "test_database")
    monkeypatch.setenv("DATABASE_USER", "test_user")
    monkeypatch.setenv("DATABASE_PASSWORD", "test-password")
    monkeypatch.setenv("STORAGE_ROOT", "/tmp/rag-storage")

    settings = Settings(_env_file=None)

    assert settings.app_name == "Test RAG API"
    assert settings.environment == "testing"
    assert settings.debug is True

    assert settings.database_host == "localhost"
    assert settings.database_port == 5433
    assert settings.database_name == "test_database"
    assert settings.database_user == "test_user"
    assert settings.database_password == "test-password"

    assert settings.storage_root == Path("/tmp/rag-storage")


def test_settings_require_database_password(monkeypatch) -> None:
    monkeypatch.delenv("DATABASE_PASSWORD", raising=False)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)
