"""
Central application settings, loaded from environment variables / .env.

Every value has a sensible local-dev default except GEMINI_API_KEY, which
must be supplied by the user (see .env.example).
"""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Gemini
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    gemini_judge_model: str = "gemini-2.5-pro"
    gemini_embedding_model: str = "models/text-embedding-004"

    # Vector store
    chroma_persist_dir: str = "data/chroma"
    chroma_collection_name: str = "rag_documents"

    # Ingestion
    upload_dir: str = "data/uploads"
    chunk_size: int = 1000
    chunk_overlap: int = 150

    # Retrieval
    retrieval_k: int = 4

    # Frontend
    api_base_url: str = "http://localhost:8000"

    @property
    def judge_model(self) -> str:
        return self.gemini_judge_model or self.gemini_model

    def ensure_dirs(self) -> None:
        Path(self.chroma_persist_dir).mkdir(parents=True, exist_ok=True)
        Path(self.upload_dir).mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings
