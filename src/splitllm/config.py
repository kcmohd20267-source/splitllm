"""
Typed configuration for SplitLLM.

Loads from environment variables (or a .env file) via pydantic-settings.
Every field has a sensible default so the router works out of the box with
no config — useful for local dev and CI.
"""
from __future__ import annotations

from typing import Optional

try:
    from pydantic_settings import BaseSettings, SettingsConfigDict
    _HAS_PYDANTIC = True
except ImportError:  # pragma: no cover
    _HAS_PYDANTIC = False


# Fallback config object when pydantic-settings isn't installed.
class _FallbackConfig:
    def __init__(self, **kwargs: object) -> None:
        # Start from defaults, override with env, then kwargs.
        for k, v in self._defaults().items():
            setattr(self, k, v)
        import os
        for k in self._defaults():
            env_key = k.upper()
            if env_key in os.environ:
                raw = os.environ[env_key]
                # crude type coercion
                cur = getattr(self, k)
                if isinstance(cur, bool):
                    setattr(self, k, raw.lower() in ("1", "true", "yes"))
                elif isinstance(cur, float):
                    setattr(self, k, float(raw))
                elif isinstance(cur, int):
                    setattr(self, k, int(raw))
                else:
                    setattr(self, k, raw)
        for k, v in kwargs.items():
            setattr(self, k, v)

    @staticmethod
    def _defaults() -> dict:
        return {
            "fireworks_api_key": "",
            "local_url": "http://localhost:11434",
            "local_model": "phi3",
            "remote_model": "accounts/fireworks/models/deepseek-v4-pro",
            "complexity_threshold": 0.55,
            "semantic_blend": 0.25,
            "local_timeout": 12.0,
            "remote_timeout": 30.0,
            "remote_retries": 2,
            "remote_backoff": 0.8,
            "history_size": 200,
            "enable_adaptive_threshold": True,
            "enable_adversarial_guard": True,
            "enable_circuit_breaker": True,
            "enable_dead_letter_queue": True,
            "monthly_budget_usd": 0.0,
            "log_level": "INFO",
        }


if _HAS_PYDANTIC:
    class Settings(BaseSettings):
        """Runtime configuration loaded from env / .env file."""

        model_config = SettingsConfigDict(
            env_prefix="",
            env_file=".env",
            env_file_encoding="utf-8",
            extra="ignore",
        )

        # Backend credentials & endpoints
        fireworks_api_key: str = ""
        local_url: str = "http://localhost:11434"
        local_model: str = "phi3"
        remote_model: str = "accounts/fireworks/models/deepseek-v4-pro"

        # Classifier
        complexity_threshold: float = 0.55
        semantic_blend: float = 0.25

        # Timeouts & retries
        local_timeout: float = 12.0
        remote_timeout: float = 30.0
        remote_retries: int = 2
        remote_backoff: float = 0.8
        history_size: int = 200

        # Infrastructure toggles
        enable_adaptive_threshold: bool = True
        enable_adversarial_guard: bool = True
        enable_circuit_breaker: bool = True
        enable_dead_letter_queue: bool = True
        monthly_budget_usd: float = 0.0  # 0 = unlimited

        # Observability
        log_level: str = "INFO"

    def get_settings(**overrides: object) -> Settings:
        """Return a Settings instance, optionally overriding fields."""
        return Settings(**overrides)  # type: ignore[arg-type]

else:  # pragma: no cover
    # pydantic-settings not installed — use the fallback config.
    class Settings(_FallbackConfig):  # type: ignore[no-redef]
        """Runtime configuration (fallback mode without pydantic)."""
        pass

    def get_settings(**overrides: object) -> Settings:
        return Settings(**overrides)
