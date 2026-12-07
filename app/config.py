from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # Gemini
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    embed_model: str = "gemini-embedding-001"
    embed_dim: int = 768

    # Plan B
    embedding_provider: str = "gemini"
    llm_provider: str = "gemini"
    ollama_base_url: str = "http://ollama:11434"
    ollama_embed_model: str = "nomic-embed-text"
    ollama_llm_model: str = "llama3.2:3b"

    # Postgres
    database_url: str = "postgresql://megalabs:megalabs@localhost:5433/megalabs"

    # Recuperación
    min_sim: float = 0.68
    top_k: int = 5
    candidates: int = 20
    rrf_k: int = 60

    # Ingesta
    ingest_on_startup: bool = True
    docs_dir: str = str(BASE_DIR / "docs")
    cache_path: str = str(BASE_DIR / ".cache" / "embeddings.sqlite3")

    # Evaluación
    eval_judge_model: str = "gemini-3.1-flash-lite"
    eval_sleep_seconds: float = 6.0


settings = Settings()
