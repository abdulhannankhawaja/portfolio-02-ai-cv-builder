"""Centralized application settings and constants.

All configuration and secrets are loaded from environment variables (or a local
`.env` file during development). No other module should call `os.getenv` directly
or hard-code API keys, model names, or loop limits.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent
PROMPTS_DIR = BASE_DIR / "app" / "prompts"
STATIC_DIR = BASE_DIR / "app" / "static"
DATA_DIR = BASE_DIR / "data"

# File formats allowed for CVs and JDs (Core: PDF/DOCX; Bonus B5: TXT/MD).
ALLOWED_CV_EXTENSIONS = frozenset({".pdf", ".docx", ".txt", ".md"})
ALLOWED_JD_EXTENSIONS = frozenset({".pdf", ".docx", ".txt", ".md"})

# Canary token injected into agent system prompts so output guardrails can
# detect accidental system-prompt leakage without exposing the real prompt.
PROMPT_LEAK_CANARY = "CV-GUARD-CANARY-9F4A2C"


class Settings(BaseSettings):
    """Typed environment settings validated at startup."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- App & Runtime ---
    app_name: str = "AI CV Builder & Optimizer"
    app_version: str = "0.1.0"
    app_env: Literal["development", "test", "production"] = "development"
    log_level: str = "INFO"
    allowed_origins: str = "http://127.0.0.1:8000,http://localhost:8000"

    # --- Persistence ---
    database_url: str = "sqlite:///./data/cv_builder.db"

    # --- LLM Providers (free-tier APIs; secrets from env only) ---
    gemini_api_key: str = ""
    gemini_model_fast: str = "gemini-3.5-flash-lite"
    gemini_model_writer: str = "gemini-3.5-flash-lite"

    groq_api_key: str = ""
    groq_model_verifier: str = "openai/gpt-oss-120b"
    groq_model_judge: str = "qwen/qwen3.8-27b"
    groq_model_guard: str = "meta-llama/llama-prompt-guard-2-86m"

    cerebras_api_key: str = ""
    cerebras_model_fallback: str = "llama-3.3-70b"

    openrouter_api_key: str = ""
    openrouter_model_fallback: str = "openrouter/free"

    # --- Observability (Langfuse Cloud Free) ---
    langfuse_enabled: bool = False
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"

    # --- Guardrails & Limits ---
    max_upload_size_mb: int = Field(default=5, ge=1, le=20)
    max_pdf_pages: int = Field(default=10, ge=1, le=30)
    min_cv_text_chars: int = Field(default=50, ge=10, le=500)
    max_jd_chars: int = Field(default=20_000, ge=500, le=100_000)
    max_jd_warn_chars: int = Field(default=12_000, ge=500, le=100_000)
    min_jd_chars: int = Field(default=80, ge=20, le=1_000)
    max_answer_chars: int = Field(default=2_000, ge=100, le=10_000)
    max_interview_questions: int = Field(default=12, ge=1, le=25)
    max_gap_questions: int = Field(default=5, ge=1, le=15)
    max_fact_check_retries: int = Field(default=2, ge=0, le=5)

    # --- External Call Resilience ---
    llm_timeout_seconds: int = Field(default=45, ge=5, le=180)
    llm_max_retries: int = Field(default=2, ge=0, le=5)
    rate_limit_per_minute: int = Field(default=20, ge=1, le=300)

    # --- Cost Tracking (actual free-tier spend = $0) ---
    est_input_cost_per_1m: float = Field(default=0.0, ge=0.0)
    est_output_cost_per_1m: float = Field(default=0.0, ge=0.0)

    @property
    def max_upload_size_bytes(self) -> int:
        """Maximum allowed upload payload size in bytes."""
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def cors_origins_list(self) -> list[str]:
        """Parse comma-separated CORS origins cleanly."""
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]

    @property
    def is_postgres(self) -> bool:
        """Return True when connected to PostgreSQL (production/Neon)."""
        return self.database_url.startswith(("postgres://", "postgresql://", "postgresql+"))

    @property
    def has_gemini(self) -> bool:
        return bool(self.gemini_api_key and "your_" not in self.gemini_api_key)

    @property
    def has_groq(self) -> bool:
        return bool(self.groq_api_key and "your_" not in self.groq_api_key)

    @property
    def has_cerebras(self) -> bool:
        return bool(self.cerebras_api_key and "your_" not in self.cerebras_api_key)

    @property
    def has_openrouter(self) -> bool:
        return bool(self.openrouter_api_key and "your_" not in self.openrouter_api_key)

    @property
    def has_langfuse(self) -> bool:
        return bool(self.langfuse_enabled and self.langfuse_public_key and self.langfuse_secret_key)

    def secret_values(self) -> list[str]:
        """Return non-empty secrets strictly for output leak checks and redaction."""
        candidates = [
            self.gemini_api_key,
            self.groq_api_key,
            self.cerebras_api_key,
            self.openrouter_api_key,
            self.langfuse_secret_key,
            self.database_url if self.is_postgres else "",
        ]
        return [v for v in candidates if v and len(v) >= 8 and "your_" not in v]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings singleton."""
    return Settings()
