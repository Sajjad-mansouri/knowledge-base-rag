from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field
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

    database_host: str = "127.0.0.1"
    database_port: int = 5432
    database_name: str = "knowledge_base"
    database_user: str = "rag_user"
    database_password: str = Field(
        validation_alias=AliasChoices("DATABASE_PASSWORD", "POSTGRES_PASSWORD")
    )

    storage_root: Path = Path("storage")


@lru_cache
def get_settings() -> Settings:
    return Settings()
