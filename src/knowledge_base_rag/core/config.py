from functools import lru_cache
from typing import Literal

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


@lru_cache
def get_settings() -> Settings:
    return Settings()
