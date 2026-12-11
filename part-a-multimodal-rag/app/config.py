from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str = ""
    gemini_vision_model: str = "gemini-3.5-flash"
    gemini_chat_model: str = "gemini-3.5-flash-lite"
    gemini_embedding_model: str = "models/gemini-embedding-001"

    chroma_persist_dir: Path = Path("data/chroma_db")
    chroma_collection_name: str = "mandiri_multimodal_rag"

    pdf_render_dpi: int = 200
    max_concurrent_pages: int = 3
    default_top_k: int = 6
    chunk_size: int = 1200
    chunk_overlap: int = 200


@lru_cache
def get_settings() -> Settings:
    return Settings()
