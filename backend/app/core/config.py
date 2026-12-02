"""Runtime configuration from environment variables (.env supported). No secrets in code."""
from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

from app.core.paths import ROOT

load_dotenv(ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    llm_provider: str = os.environ.get("KAIKAU_LLM_PROVIDER", "anthropic")   # anthropic | none
    model: str = os.environ.get("KAIKAU_MODEL", "claude-opus-5-5")
    effort: str = os.environ.get("KAIKAU_EFFORT", "medium")                   # low | medium | high | xhigh | max
    max_tokens: int = int(os.environ.get("KAIKAU_MAX_TOKENS", "32000"))
    refusal_fallbacks: bool = os.environ.get("KAIKAU_REFUSAL_FALLBACKS", "1") == "1"
    max_tool_rounds: int = int(os.environ.get("KAIKAU_MAX_TOOL_ROUNDS", "6"))
    cors_origins: str = os.environ.get("KAIKAU_CORS_ORIGINS", "http://localhost:3000")
    cors_origin_regex: str | None = os.environ.get("KAIKAU_CORS_ORIGIN_REGEX") or None   # e.g. ^https://kaikau-soya.*\.vercel\.app$

    @property
    def llm_available(self) -> bool:
        if self.llm_provider == "none":
            return False
        return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN") or os.environ.get("ANTHROPIC_PROFILE"))


settings = Settings()
