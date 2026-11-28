"""Persistent non-secret harness configuration for EM Harness."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

ProviderType = Literal["openai", "anthropic", "gemini"]
ReasoningEffort = Literal["off", "low", "medium", "high"]

DEFAULT_ENDPOINTS: dict[ProviderType, str] = {
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
}

DEFAULT_MODELS: dict[ProviderType, str] = {
    "openai": "gpt-4o",
    "anthropic": "claude-sonnet-4-20250514",
    "gemini": "gemini-2.5-pro",
}

DEFAULT_SECRETS: dict[ProviderType, str] = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GEMINI_API_KEY",
}


class ProviderSettings(BaseModel):
    """Provider-agnostic LLM server configuration. Never stores raw API keys."""

    provider: ProviderType = "openai"
    base_url: str = Field(default=DEFAULT_ENDPOINTS["openai"])
    model: str = Field(default=DEFAULT_MODELS["openai"])
    api_key_ref: str = Field(
        default="${secret:OPENAI_API_KEY}",
        description="Must be a ${secret:KEY_NAME} placeholder or empty for local keyless servers.",
    )
    timeout_seconds: float = Field(default=60.0, ge=5.0, le=600.0)
    max_tokens: int = Field(default=4096, ge=64, le=128000)
    context_window_tokens: int | None = Field(
        default=None,
        ge=1024,
        description="Optional explicit context window override; prompted from user when model size is unknown.",
    )
    compaction_threshold: float = Field(
        default=0.80,
        ge=0.50,
        le=0.95,
        description="Trigger automatic context compaction when estimated usage reaches this ratio.",
    )
    thinking_enabled: bool = Field(
        default=True,
        description="Enable native provider thinking/reasoning blocks when supported.",
    )
    reasoning_effort: ReasoningEffort = Field(
        default="medium",
        description="Reasoning depth for OpenAI-compatible reasoning models (off/low/medium/high).",
    )
    thinking_budget_tokens: int = Field(
        default=2048,
        ge=0,
        le=65536,
        description="Thinking token budget for Anthropic/Gemini thinking-capable models.",
    )
    show_thinking: bool = Field(
        default=True,
        description="Display sanitized model reasoning blocks in the TUI.",
    )

    @field_validator("api_key_ref")
    @classmethod
    def validate_secret_reference(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            return ""
        if not (stripped.startswith("${secret:") and stripped.endswith("}")):
            raise ValueError(
                "api_key_ref must use ${secret:KEY_NAME} syntax; raw secrets are forbidden in config."
            )
        key_name = stripped[len("${secret:") : -1]
        if not key_name or not all(ch.isalnum() or ch in "_-" for ch in key_name):
            raise ValueError(f"Invalid secret placeholder key name: {key_name!r}")
        return stripped

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        if not (cleaned.startswith("https://") or cleaned.startswith("http://")):
            raise ValueError("base_url must begin with http:// or https://")
        return cleaned


class HarnessSettings(BaseModel):
    """Top-level non-secret settings persisted outside mode directories."""

    llm: ProviderSettings = Field(default_factory=ProviderSettings)
    model_context_windows: dict[str, int] = Field(
        default_factory=dict,
        description="User-supplied context window sizes (in tokens) keyed by model name.",
    )
    default_mode: str = "base"
    tool_timeout_seconds: float = Field(default=5.0, ge=0.1, le=60.0)
    tool_max_memory_mb: int = Field(default=64, ge=8, le=512)
    max_scrollback_lines: int = Field(default=500, ge=100, le=5000)
    max_in_memory_thinking_turns: int = Field(default=2, ge=0, le=20)


def get_harness_home(override: Path | None = None) -> Path:
    """Return ~/.em-harness/ (or an explicit override for testing)."""
    home = (override or (Path.home() / ".em-harness")).expanduser().resolve()
    home.mkdir(parents=True, exist_ok=True)
    return home


def get_settings_path(harness_home: Path | None = None) -> Path:
    return get_harness_home(harness_home) / "settings.json"


def load_settings(harness_home: Path | None = None) -> HarnessSettings:
    path = get_settings_path(harness_home)
    if not path.exists():
        settings = HarnessSettings()
        save_settings(settings, harness_home=harness_home)
        return settings
    raw = json.loads(path.read_text(encoding="utf-8"))
    return HarnessSettings.model_validate(raw)


def save_settings(settings: HarnessSettings, harness_home: Path | None = None) -> Path:
    path = get_settings_path(harness_home)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(settings.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return path
