from knowledge_base_rag.core.config import Settings


def test_settings_use_default_values() -> None:
    settings = Settings(_env_file=None)

    assert settings.app_name == "Knowledge Base RAG API"
    assert settings.app_version == "0.1.0"
    assert settings.environment == "development"
    assert settings.debug is False


def test_settings_load_environment_variables(monkeypatch) -> None:
    monkeypatch.setenv("APP_NAME", "Test RAG API")
    monkeypatch.setenv("ENVIRONMENT", "testing")
    monkeypatch.setenv("DEBUG", "true")

    settings = Settings(_env_file=None)

    assert settings.app_name == "Test RAG API"
    assert settings.environment == "testing"
    assert settings.debug is True
