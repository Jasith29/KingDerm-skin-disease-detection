"""
config.py
─────────
Central place to load environment variables (from .env) into typed settings.
Nothing else in the project should call os.getenv() directly — always
import `settings` from here instead, so there's exactly one source of truth.
"""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # ── Database ──
    DATABASE_URL: str

    # ── JWT Auth (used starting Phase 5) ──
    SECRET_KEY: str = "change-me"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60

    # ── Gemini API (used for AI-generated report explanations) ──
    GEMINI_API_KEY: str = ""

    # ── LLM (PDF report narrative) — Hugging Face free Inference API ──
    HUGGINGFACE_API_KEY: str = ""

    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parent.parent / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


# Single shared instance — import this everywhere else.
settings = Settings()
