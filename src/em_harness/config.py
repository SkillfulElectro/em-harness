"""Persistent non-secret harness configuration for EM Harness."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
import re
from collections.abc import Mapping
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from em_harness.security.approval import ApprovalPolicy

DEFAULT_FALLBACK_MAX_TOKENS = 4096


def _resolve_context_window_tokens(
    model: str,
    *,
    configured_override: int | None = None,
    custom_registry: Mapping[str, int] | None = None,
) -> int | None:
    """Lazily resolve model context window without creating a top-level import cycle with em_harness.llm."""
    from em_harness.llm.context import resolve_context_window

    return resolve_context_window(
        model,
        configured_override=configured_override,
        custom_registry=custom_registry,
    )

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

DEFAULT_PROVIDER_NAMES: dict[ProviderType, str] = {
    "openai": "OpenAI Default",
    "anthropic": "Anthropic Default",
    "gemini": "Gemini Default",
}

_SLUG_RE = re.compile(r"[^a-z0-9_-]+")


def slugify_provider_id(name: str, fallback: str = "provider") -> str:
    """Create a deterministic, filesystem-safe provider profile identifier."""
    cleaned = _SLUG_RE.sub("-", name.strip().lower()).strip("-_")
    return cleaned or fallback


def _validate_secret_ref_value(value: str) -> str:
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


def _validate_base_url_value(value: str) -> str:
    cleaned = value.strip().rstrip("/")
    if not (cleaned.startswith("https://") or cleaned.startswith("http://")):
        raise ValueError("base_url must begin with http:// or https://")
    return cleaned


class ModelEntry(BaseModel):
    """A single model identifier and optional context window size under a provider profile."""

    model_id: str = Field(min_length=1, description="Model identifier sent to the AI server.")
    context_window_tokens: int | None = Field(
        default=None,
        ge=1024,
        description="Optional explicit context window size (in tokens) for this model on this provider.",
    )
    max_tokens: int | None = Field(
        default=None,
        ge=64,
        description="Optional per-model max completion output tokens override (None = match context length).",
    )

    @field_validator("model_id")
    @classmethod
    def validate_model_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("model_id cannot be empty.")
        return cleaned


class ProviderSettings(BaseModel):
    """Active provider-agnostic LLM server configuration. Never stores raw API keys."""

    provider: ProviderType = "openai"
    base_url: str = Field(default=DEFAULT_ENDPOINTS["openai"])
    model: str = Field(default=DEFAULT_MODELS["openai"])
    api_key_ref: str = Field(
        default="${secret:OPENAI_API_KEY}",
        description="Must be a ${secret:KEY_NAME} placeholder or empty for local keyless servers.",
    )
    timeout_seconds: float = Field(default=60.0, ge=5.0, le=600.0)
    max_tokens: int | None = Field(
        default=None,
        ge=64,
        description="Maximum completion output tokens; defaults to the active model's context length.",
    )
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
    stream_enabled: bool = Field(
        default=True,
        description="Stream assistant thinking and response tokens in real time when supported.",
    )

    @field_validator("api_key_ref")
    @classmethod
    def validate_secret_reference(cls, value: str) -> str:
        return _validate_secret_ref_value(value)

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: str) -> str:
        return _validate_base_url_value(value)

    @model_validator(mode="after")
    def _default_max_tokens_to_context_len(self) -> ProviderSettings:
        if self.max_tokens is None:
            ctx = _resolve_context_window_tokens(
                self.model,
                configured_override=self.context_window_tokens,
            )
            self.max_tokens = ctx if ctx is not None else DEFAULT_FALLBACK_MAX_TOKENS
        return self


class ProviderProfile(BaseModel):
    """Named AI provider entry supporting multiple models with distinct context windows."""

    id: str = Field(min_length=1, description="Stable profile identifier (e.g., openai-cloud, local-ollama).")
    name: str = Field(min_length=1, description="Human-readable provider display name.")
    provider: ProviderType = "openai"
    base_url: str = Field(default=DEFAULT_ENDPOINTS["openai"])
    api_key_ref: str = Field(
        default="${secret:OPENAI_API_KEY}",
        description="Must be a ${secret:KEY_NAME} placeholder or empty for local keyless servers.",
    )
    models: list[ModelEntry] = Field(
        default_factory=list,
        description="Configured model IDs and their context window sizes for this provider.",
    )
    active_model: str = Field(
        default="",
        description="Currently selected model ID within this provider profile.",
    )
    timeout_seconds: float = Field(default=60.0, ge=5.0, le=600.0)
    max_tokens: int | None = Field(
        default=None,
        ge=64,
        description="Optional provider-level max output tokens override (None = match active model context length).",
    )
    compaction_threshold: float = Field(default=0.80, ge=0.50, le=0.95)
    thinking_enabled: bool = True
    reasoning_effort: ReasoningEffort = "medium"
    thinking_budget_tokens: int = Field(default=2048, ge=0, le=65536)
    show_thinking: bool = True
    stream_enabled: bool = True

    @field_validator("id")
    @classmethod
    def validate_id(cls, value: str) -> str:
        cleaned = slugify_provider_id(value, fallback="")
        if not cleaned:
            raise ValueError("Provider profile id must contain alphanumeric characters.")
        return cleaned

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Provider profile name cannot be empty.")
        return cleaned

    @field_validator("api_key_ref")
    @classmethod
    def validate_secret_reference(cls, value: str) -> str:
        return _validate_secret_ref_value(value)

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: str) -> str:
        return _validate_base_url_value(value)

    @model_validator(mode="after")
    def _ensure_models_and_active_model(self) -> ProviderProfile:
        deduped: list[ModelEntry] = []
        seen: dict[str, int] = {}
        for entry in self.models:
            key = entry.model_id.strip()
            if key in seen:
                deduped[seen[key]] = entry
            else:
                seen[key] = len(deduped)
                deduped.append(entry)
        self.models = deduped

        desired = self.active_model.strip()
        if not self.models:
            fallback_model = desired or DEFAULT_MODELS[self.provider]
            self.models = [ModelEntry(model_id=fallback_model)]
            self.active_model = fallback_model
        elif not desired:
            self.active_model = self.models[0].model_id
        elif desired not in seen:
            self.models.append(ModelEntry(model_id=desired))
            self.active_model = desired
        else:
            self.active_model = desired
        return self

    def get_model_entry(self, model_id: str | None = None) -> ModelEntry | None:
        target = (model_id or self.active_model).strip()
        for entry in self.models:
            if entry.model_id == target:
                return entry
        return None

    def upsert_model(
        self,
        model_id: str,
        *,
        context_window_tokens: int | None = None,
        max_tokens: int | None = None,
        activate: bool = False,
    ) -> ModelEntry:
        cleaned = model_id.strip()
        new_entry = ModelEntry(
            model_id=cleaned,
            context_window_tokens=context_window_tokens,
            max_tokens=max_tokens,
        )
        for idx, existing in enumerate(self.models):
            if existing.model_id == cleaned:
                self.models[idx] = new_entry
                if activate:
                    self.active_model = cleaned
                return new_entry
        self.models.append(new_entry)
        if activate or not self.active_model:
            self.active_model = cleaned
        return new_entry

    def remove_model(self, model_id: str) -> bool:
        cleaned = model_id.strip()
        if len(self.models) <= 1:
            return False
        kept = [m for m in self.models if m.model_id != cleaned]
        if len(kept) == len(self.models):
            return False
        self.models = kept
        if self.active_model == cleaned:
            self.active_model = self.models[0].model_id
        return True

    def resolved_max_tokens(
        self,
        model_id: str | None = None,
        *,
        custom_registry: Mapping[str, int] | None = None,
    ) -> int:
        """Resolve effective max output tokens, defaulting to the model's context length."""
        entry = self.get_model_entry(model_id)
        if entry is None:
            entry = self.models[0]
        if entry.max_tokens is not None:
            return entry.max_tokens
        if self.max_tokens is not None:
            return self.max_tokens
        ctx = _resolve_context_window_tokens(
            entry.model_id,
            configured_override=entry.context_window_tokens,
            custom_registry=custom_registry,
        )
        return ctx if ctx is not None else DEFAULT_FALLBACK_MAX_TOKENS

    def to_provider_settings(
        self,
        model_id: str | None = None,
        *,
        custom_registry: Mapping[str, int] | None = None,
    ) -> ProviderSettings:
        entry = self.get_model_entry(model_id)
        if entry is None:
            entry = self.models[0]
        return ProviderSettings(
            provider=self.provider,
            base_url=self.base_url,
            model=entry.model_id,
            api_key_ref=self.api_key_ref,
            timeout_seconds=self.timeout_seconds,
            max_tokens=self.resolved_max_tokens(
                entry.model_id, custom_registry=custom_registry
            ),
            context_window_tokens=entry.context_window_tokens,
            compaction_threshold=self.compaction_threshold,
            thinking_enabled=self.thinking_enabled,
            reasoning_effort=self.reasoning_effort,
            thinking_budget_tokens=self.thinking_budget_tokens,
            show_thinking=self.show_thinking,
            stream_enabled=self.stream_enabled,
        )

    @classmethod
    def from_provider_settings(
        cls,
        settings: ProviderSettings,
        *,
        profile_id: str | None = None,
        name: str | None = None,
        fallback_context_window: int | None = None,
    ) -> ProviderProfile:
        resolved_name = (name or DEFAULT_PROVIDER_NAMES[settings.provider]).strip()
        resolved_id = slugify_provider_id(profile_id or f"{settings.provider}-default")
        ctx = (
            settings.context_window_tokens
            if settings.context_window_tokens is not None
            else fallback_context_window
        )
        resolved_ctx = _resolve_context_window_tokens(
            settings.model,
            configured_override=ctx,
        )
        default_max = resolved_ctx if resolved_ctx is not None else DEFAULT_FALLBACK_MAX_TOKENS
        profile_max = (
            None
            if settings.max_tokens is None or settings.max_tokens == default_max
            else settings.max_tokens
        )
        return cls(
            id=resolved_id,
            name=resolved_name,
            provider=settings.provider,
            base_url=settings.base_url,
            api_key_ref=settings.api_key_ref,
            models=[ModelEntry(model_id=settings.model, context_window_tokens=ctx)],
            active_model=settings.model,
            timeout_seconds=settings.timeout_seconds,
            max_tokens=profile_max,
            compaction_threshold=settings.compaction_threshold,
            thinking_enabled=settings.thinking_enabled,
            reasoning_effort=settings.reasoning_effort,
            thinking_budget_tokens=settings.thinking_budget_tokens,
            show_thinking=settings.show_thinking,
            stream_enabled=settings.stream_enabled,
        )


class HarnessSettings(BaseModel):
    """Top-level non-secret settings persisted outside mode directories."""

    llm: ProviderSettings = Field(default_factory=ProviderSettings)
    providers: list[ProviderProfile] = Field(
        default_factory=list,
        description="Named AI provider profiles (multiple allowed per server type), each with multiple models.",
    )
    active_provider_id: str = Field(
        default="",
        description="Identifier of the currently active provider profile in `providers`.",
    )
    model_context_windows: dict[str, int] = Field(
        default_factory=dict,
        description="User-supplied fallback context window sizes (in tokens) keyed by model name.",
    )
    default_mode: str = "base"
    approval_policy: ApprovalPolicy = Field(
        default="auto_safe",
        description="Tool approval policy: 'auto_approve', 'auto_safe', or 'always_review'.",
    )
    shell_timeout_seconds: float | None = Field(
        default=None,
        description="Deprecated; shell commands run without a timeout and can be cancelled via Stop.",
    )
    tool_timeout_seconds: float = Field(default=5.0, ge=0.1, le=60.0)
    tool_max_memory_mb: int = Field(default=64, ge=8, le=512)
    max_scrollback_lines: int = Field(default=500, ge=100, le=5000)
    max_in_memory_thinking_turns: int = Field(default=2, ge=0, le=20)
    workspace_backend: Literal["host", "oci"] = Field(
        default="host",
        description="Active workspace backend: 'host' directory or daemonless 'oci' image rootfs.",
    )
    workspace_image: str = Field(
        default="ubuntu:24.04",
        description="Default daemonless OCI workspace image reference (e.g. 'ubuntu:24.04').",
    )
    workspace_mount_mode: Literal["isolated", "bind"] = Field(
        default="isolated",
        description="OCI workspace mount mode: 'isolated' CoW copy or 'bind' host directory.",
    )
    sandbox_idle_timeout_seconds: float = Field(
        default=30.0,
        ge=1.0,
        le=600.0,
        description="Idle seconds before daemonless OCI rootfs/microVM runtimes auto-shutdown.",
    )
    auto_memory_reclaim_enabled: bool = Field(
        default=True,
        description="Automatically unload idle subsystems, caches, and OS heap arenas.",
    )
    auto_memory_reclaim_interval_seconds: float = Field(
        default=20.0,
        ge=5.0,
        le=300.0,
        description="Background interval in seconds for automatic idle memory reclamation.",
    )
    text_direction: Literal["auto", "rtl", "ltr"] = Field(
        default="auto",
        description="TUI text direction for Persian, Arabic, and mixed RTL/LTR languages ('auto', 'rtl', or 'ltr').",
    )
    rtl_shaping_enabled: bool = Field(
        default=True,
        description="Enable built-in pure-Python Arabic/Persian contextual glyph shaping and visual BiDi reordering.",
    )
    api_delay_min_seconds: float = Field(
        default=2.0,
        ge=0.0,
        le=60.0,
        description="Minimum random break in seconds between sending consecutive API messages.",
    )
    api_delay_max_seconds: float = Field(
        default=5.0,
        ge=0.0,
        le=60.0,
        description="Maximum random break in seconds between sending consecutive API messages.",
    )
    thermal_guard_enabled: bool = Field(
        default=False,
        description="Optional: pause agent execution when any detected CPU or GPU reaches thermal_pause_temp_c until all cool to thermal_resume_temp_c.",
    )
    thermal_pause_temp_c: float = Field(
        default=85.0,
        ge=20.0,
        le=120.0,
        description="Temperature threshold in °C for any CPU or GPU that pauses execution when Thermal Guard is enabled.",
    )
    thermal_resume_temp_c: float = Field(
        default=70.0,
        ge=10.0,
        le=115.0,
        description="Target cooldown temperature in °C that all monitored CPUs and GPUs must reach before execution resumes.",
    )
    thermal_poll_interval_seconds: float = Field(
        default=5.0,
        ge=0.5,
        le=60.0,
        description="Polling interval in seconds while Thermal Guard waits for CPU/GPU temperatures to cool down.",
    )

    @model_validator(mode="after")
    def _ensure_provider_profiles(self) -> HarnessSettings:
        if self.api_delay_max_seconds < self.api_delay_min_seconds:
            self.api_delay_max_seconds = self.api_delay_min_seconds
        if self.thermal_resume_temp_c >= self.thermal_pause_temp_c:
            self.thermal_resume_temp_c = max(10.0, round(self.thermal_pause_temp_c - 1.0, 1))
        if not self.providers:
            fallback_ctx = self.model_context_windows.get(self.llm.model)
            default_profile = ProviderProfile.from_provider_settings(
                self.llm,
                profile_id=f"{self.llm.provider}-default",
                name=DEFAULT_PROVIDER_NAMES[self.llm.provider],
                fallback_context_window=fallback_ctx,
            )
            self.providers = [default_profile]
            self.active_provider_id = default_profile.id
            self.llm = default_profile.to_provider_settings(
                custom_registry=self.model_context_windows
            )
            return self

        # Deduplicate profile IDs deterministically
        deduped: list[ProviderProfile] = []
        seen_ids: set[str] = set()
        for prof in self.providers:
            pid = prof.id
            if pid in seen_ids:
                suffix = 2
                while f"{pid}-{suffix}" in seen_ids:
                    suffix += 1
                prof = prof.model_copy(update={"id": f"{pid}-{suffix}"})
            seen_ids.add(prof.id)
            deduped.append(prof)
        self.providers = deduped

        if not self.active_provider_id or self.active_provider_id not in seen_ids:
            self.active_provider_id = self.providers[0].id

        self.sync_active_llm()
        return self

    def effective_api_delay_bounds(self) -> tuple[float, float]:
        """Return effective (min, max) random API break seconds; (0.0, 0.0) when Thermal Guard is enabled."""
        if self.thermal_guard_enabled:
            return (0.0, 0.0)
        return (self.api_delay_min_seconds, self.api_delay_max_seconds)

    def get_provider(self, provider_id_or_name: str) -> ProviderProfile | None:
        needle = provider_id_or_name.strip().lower()
        if not needle:
            return None
        for prof in self.providers:
            if prof.id.lower() == needle:
                return prof
        for prof in self.providers:
            if prof.name.strip().lower() == needle:
                return prof
        return None

    def get_active_provider(self) -> ProviderProfile:
        found = self.get_provider(self.active_provider_id)
        if found is not None:
            return found
        return self.providers[0]

    def list_providers(self, server_type: ProviderType | None = None) -> list[ProviderProfile]:
        if server_type is None:
            return list(self.providers)
        return [p for p in self.providers if p.provider == server_type]

    def generate_unique_provider_id(self, desired_name: str, server_type: ProviderType) -> str:
        base = slugify_provider_id(desired_name, fallback=f"{server_type}-provider")
        existing = {p.id for p in self.providers}
        if base not in existing:
            return base
        idx = 2
        while f"{base}-{idx}" in existing:
            idx += 1
        return f"{base}-{idx}"

    def sync_active_llm(self) -> ProviderSettings:
        """Synchronize `self.llm` from the active ProviderProfile and active model."""
        active = self.get_active_provider()
        self.active_provider_id = active.id
        self.llm = active.to_provider_settings(custom_registry=self.model_context_windows)
        return self.llm

    def sync_from_llm(self) -> None:
        """Propagate direct edits on `self.llm` back into the active ProviderProfile."""
        active = self.get_active_provider()
        prev_effective_max = active.resolved_max_tokens(
            custom_registry=self.model_context_windows
        )
        active.provider = self.llm.provider
        active.base_url = self.llm.base_url
        active.api_key_ref = self.llm.api_key_ref
        active.timeout_seconds = self.llm.timeout_seconds
        if self.llm.max_tokens is None:
            active.max_tokens = None
        elif active.max_tokens is not None or self.llm.max_tokens != prev_effective_max:
            active.max_tokens = self.llm.max_tokens
        active.compaction_threshold = self.llm.compaction_threshold
        active.thinking_enabled = self.llm.thinking_enabled
        active.reasoning_effort = self.llm.reasoning_effort
        active.thinking_budget_tokens = self.llm.thinking_budget_tokens
        active.show_thinking = self.llm.show_thinking
        active.stream_enabled = self.llm.stream_enabled
        existing_entry = active.get_model_entry(self.llm.model)
        ctx = (
            self.llm.context_window_tokens
            if self.llm.context_window_tokens is not None
            else (existing_entry.context_window_tokens if existing_entry else None)
        )
        active.upsert_model(
            self.llm.model,
            context_window_tokens=ctx,
            max_tokens=existing_entry.max_tokens if existing_entry else None,
            activate=True,
        )
        self.llm = active.to_provider_settings(custom_registry=self.model_context_windows)

    def upsert_provider(self, profile: ProviderProfile, *, activate: bool = False) -> ProviderProfile:
        for idx, existing in enumerate(self.providers):
            if existing.id == profile.id:
                self.providers[idx] = profile
                if activate or self.active_provider_id == profile.id:
                    self.active_provider_id = profile.id
                    self.sync_active_llm()
                return profile
        self.providers.append(profile)
        if activate or not self.active_provider_id:
            self.active_provider_id = profile.id
            self.sync_active_llm()
        return profile

    def delete_provider(self, provider_id: str) -> bool:
        if len(self.providers) <= 1:
            return False
        kept = [p for p in self.providers if p.id != provider_id]
        if len(kept) == len(self.providers):
            return False
        self.providers = kept
        if self.active_provider_id == provider_id:
            self.active_provider_id = self.providers[0].id
        self.sync_active_llm()
        return True

    def set_active_provider(
        self,
        provider_id_or_name: str,
        *,
        model_id: str | None = None,
    ) -> ProviderProfile:
        profile = self.get_provider(provider_id_or_name)
        if profile is None:
            raise KeyError(f"Unknown provider profile: {provider_id_or_name!r}")
        if model_id is not None and model_id.strip():
            entry = profile.get_model_entry(model_id)
            if entry is None:
                raise KeyError(
                    f"Model {model_id!r} is not configured under provider '{profile.name}' ({profile.id})."
                )
            profile.active_model = entry.model_id
        self.active_provider_id = profile.id
        self.sync_active_llm()
        return profile

    def set_active_model(self, model_id: str) -> ModelEntry:
        active = self.get_active_provider()
        entry = active.get_model_entry(model_id)
        if entry is None:
            raise KeyError(
                f"Model {model_id!r} is not configured under active provider '{active.name}' ({active.id})."
            )
        active.active_model = entry.model_id
        self.sync_active_llm()
        return entry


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
    payload = settings.model_dump_json(indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".settings.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return path
