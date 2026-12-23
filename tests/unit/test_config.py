from pathlib import Path

import pytest
from pydantic import ValidationError

from knowledge_base_rag.core.config import Settings


def test_settings_use_default_values(monkeypatch) -> None:
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    monkeypatch.setenv("DATABASE_PASSWORD", "test-password")
    monkeypatch.delenv("DATABASE_NAME", raising=False)
    monkeypatch.delenv("GEMINI_GENERATION_MODEL", raising=False)
    monkeypatch.delenv("RAG_MAX_CONTEXT_TOKENS", raising=False)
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
    assert settings.max_upload_size_bytes == 20 * 1024 * 1024
    assert settings.max_docx_archive_files == 1000
    assert settings.max_docx_uncompressed_size_bytes == 100 * 1024 * 1024
    assert settings.gemini_generation_model == "gemini-3.5-flash-lite"
    assert settings.gemini_generation_temperature == 0.2
    assert settings.gemini_generation_max_output_tokens == 2048
    assert settings.rag_max_context_tokens == 8000
    assert settings.gemini_judge_model == "gemini-3.5-flash-lite"
    assert settings.gemini_judge_temperature == 0.0
    assert settings.gemini_judge_max_output_tokens == 4096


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
    monkeypatch.setenv("MAX_UPLOAD_SIZE_BYTES", "10485760")
    monkeypatch.setenv("MAX_DOCX_ARCHIVE_FILES", "500")
    monkeypatch.setenv("MAX_DOCX_UNCOMPRESSED_SIZE_BYTES", "52428800")
    monkeypatch.setenv(
        "GEMINI_GENERATION_MODEL",
        "gemini-test-model",
    )
    monkeypatch.setenv("GEMINI_GENERATION_TEMPERATURE", "0.5")
    monkeypatch.setenv("GEMINI_GENERATION_MAX_OUTPUT_TOKENS", "4096")
    monkeypatch.setenv("GEMINI_JUDGE_MODEL", "gemini-judge-test")
    monkeypatch.setenv("GEMINI_JUDGE_TEMPERATURE", "0.3")
    monkeypatch.setenv("GEMINI_JUDGE_MAX_OUTPUT_TOKENS", "8192")
    monkeypatch.setenv("RAG_MAX_CONTEXT_TOKENS", "12000")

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
    assert settings.max_upload_size_bytes == 10 * 1024 * 1024
    assert settings.max_docx_archive_files == 500
    assert settings.max_docx_uncompressed_size_bytes == 50 * 1024 * 1024
    assert settings.gemini_generation_model == "gemini-test-model"

    assert settings.gemini_generation_temperature == 0.5
    assert settings.gemini_generation_max_output_tokens == 4096
    assert settings.rag_max_context_tokens == 12000
    assert settings.gemini_judge_model == "gemini-judge-test"
    assert settings.gemini_judge_temperature == 0.3
    assert settings.gemini_judge_max_output_tokens == 8192


def test_settings_require_database_password(monkeypatch) -> None:
    monkeypatch.delenv("DATABASE_PASSWORD", raising=False)
    monkeypatch.delenv("POSTGRES_PASSWORD", raising=False)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.parametrize("invalid_size", [0, -1, -1024])
def test_settings_reject_invalid_upload_size(
    monkeypatch,
    invalid_size: int,
) -> None:
    monkeypatch.setenv("DATABASE_PASSWORD", "test-password")

    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            max_upload_size_bytes=invalid_size,
        )


@pytest.mark.parametrize("invalid_count", [0, -1, -100])
def test_settings_reject_invalid_docx_archive_file_count(
    monkeypatch,
    invalid_count: int,
) -> None:
    monkeypatch.setenv("DATABASE_PASSWORD", "test-password")

    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            max_docx_archive_files=invalid_count,
        )


@pytest.mark.parametrize("invalid_size", [0, -1, -1024])
def test_settings_reject_invalid_docx_uncompressed_size(
    monkeypatch,
    invalid_size: int,
) -> None:
    monkeypatch.setenv("DATABASE_PASSWORD", "test-password")

    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            max_docx_uncompressed_size_bytes=invalid_size,
        )


def test_gemini_api_key_is_optional(monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_PASSWORD", "test-password")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    settings = Settings(_env_file=None)

    assert settings.gemini_api_key is None


def test_settings_load_gemini_api_key(monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_PASSWORD", "test-password")
    monkeypatch.setenv("GEMINI_API_KEY", "test-api-key")

    settings = Settings(_env_file=None)

    assert settings.gemini_api_key is not None
    assert settings.gemini_api_key.get_secret_value() == "test-api-key"
    assert "test-api-key" not in repr(settings.gemini_api_key)


@pytest.mark.parametrize("temperature", [-0.1, 2.1])
def test_settings_reject_invalid_generation_temperature(
    monkeypatch,
    temperature: float,
) -> None:
    monkeypatch.setenv("DATABASE_PASSWORD", "test-password")

    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            gemini_generation_temperature=temperature,
        )


@pytest.mark.parametrize("max_tokens", [0, -1])
def test_settings_reject_invalid_generation_max_output_tokens(
    monkeypatch,
    max_tokens: int,
) -> None:
    monkeypatch.setenv("DATABASE_PASSWORD", "test-password")

    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            gemini_generation_max_output_tokens=max_tokens,
        )


@pytest.mark.parametrize("value", ["0", "-1"])
def test_settings_reject_invalid_rag_max_context_tokens(
    monkeypatch: pytest.MonkeyPatch,
    value: str,
) -> None:
    monkeypatch.setenv("DATABASE_PASSWORD", "test-password")
    monkeypatch.setenv("RAG_MAX_CONTEXT_TOKENS", value)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.parametrize("temperature", [-0.1, 2.1])
def test_settings_reject_invalid_judge_temperature(
    monkeypatch,
    temperature: float,
) -> None:
    monkeypatch.setenv("DATABASE_PASSWORD", "test-password")

    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            gemini_judge_temperature=temperature,
        )


@pytest.mark.parametrize("max_tokens", [0, -1])
def test_settings_reject_invalid_judge_max_output_tokens(
    monkeypatch,
    max_tokens: int,
) -> None:
    monkeypatch.setenv("DATABASE_PASSWORD", "test-password")

    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            gemini_judge_max_output_tokens=max_tokens,
        )
