"""
settings.py — Centralized configuration for Pathfinder.
All secrets loaded from environment variables. Never hardcoded.
"""

from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # ── API Keys ─────────────────────────────────────────────────────────────
    OPENAI_API_KEY: str
    ANTHROPIC_API_KEY: str
    TAVILY_API_KEY: str
    LANGCHAIN_API_KEY: str = ""         # Optional: LangSmith tracing

    # ── LangSmith Observability ───────────────────────────────────────────────
    LANGCHAIN_TRACING_V2: bool = True
    LANGCHAIN_PROJECT: str = "pathfinder"

    # ── Ollama (local Llama inference) ────────────────────────────────────────
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "llama3.1:8b"

    # ── Vector Store ──────────────────────────────────────────────────────────
    CHROMA_PERSIST_DIR: Path = Path("./data/chroma_db")

    # ── Pipeline Thresholds ───────────────────────────────────────────────────
    CONFIDENCE_THRESHOLD: float = 0.85
    MAX_LOOP_ITERATIONS: int = 3
    MAX_CLAIMS_PER_PASS: int = 25

    # ── API Server ────────────────────────────────────────────────────────────
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    LOG_LEVEL: str = "INFO"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
