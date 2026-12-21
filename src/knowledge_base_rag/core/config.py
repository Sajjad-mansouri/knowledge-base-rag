from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Knowledge Base RAG API"
    app_version: str = "0.1.0"
    app_description: str = "A document-based Retrieval-Augmented Generation API."

    environment: Literal["development", "testing", "production"] = "development"
    debug: bool = False
    gemini_api_key: SecretStr | None = None
    gemini_generation_model: str = "gemini-3.5-flash-lite"
    gemini_generation_temperature: float = Field(
        default=0.2,
        ge=0.0,
        le=2.0,
    )

    gemini_generation_max_output_tokens: int = Field(
        default=2048,
        gt=0,
    )
    gemini_judge_model: str = "gemini-3.5-flash-lite"
    gemini_judge_temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
    )
    gemini_judge_max_output_tokens: int = Field(
        default=4096,
        gt=0,
    )
    rag_max_context_tokens: int = Field(
        default=8000,
        gt=0,
    )

    database_host: str = "127.0.0.1"
    database_port: int = 5432
    database_name: str = "knowledge_base"
    database_user: str = "rag_user"
    database_password: str = Field(
        validation_alias=AliasChoices("DATABASE_PASSWORD", "POSTGRES_PASSWORD")
    )

    storage_root: Path = Path("storage")

    max_upload_size_bytes: int = Field(
        default=20 * 1024 * 1024,
        gt=0,
    )
    max_docx_archive_files: int = Field(
        default=1000,
        gt=0,
    )

    max_docx_uncompressed_size_bytes: int = Field(
        default=100 * 1024 * 1024,
        gt=0,
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
