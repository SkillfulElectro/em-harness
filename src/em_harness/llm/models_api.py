"""Live model discovery and metadata parsing across OpenAI, Anthropic, and Gemini APIs."""

from __future__ import annotations

from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

from em_harness.config import ProviderType
from em_harness.llm.base import (
    DiscoveredModel,
    create_http_client,
    is_loopback_url,
    raise_for_status_with_detail,
)
from em_harness.llm.context import resolve_context_window
from em_harness.security.sanitizer import sanitize_terminal_text

ANTHROPIC_VERSION = "2023-06-01"


def _as_positive_int(value: Any, *, minimum: int = 1) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= minimum else None
    if isinstance(value, float):
        iv = int(value)
        return iv if iv >= minimum else None
    if isinstance(value, str):
        cleaned = value.strip().replace(",", "").replace("_", "")
        if cleaned.isdigit():
            iv = int(cleaned)
            return iv if iv >= minimum else None
    return None


def _extract_first_int(mapping: dict[str, Any], keys: tuple[str, ...], *, minimum: int = 1) -> int | None:
    for key in keys:
        if key in mapping:
            parsed = _as_positive_int(mapping.get(key), minimum=minimum)
            if parsed is not None:
                return parsed
    return None


def _parse_openai_model_item(item: dict[str, Any]) -> DiscoveredModel | None:
    raw_id = item.get("id") or item.get("model") or item.get("name")
    if not isinstance(raw_id, str) or not raw_id.strip():
        return None
    model_id = raw_id.strip()

    display_name = ""
    for k in ("display_name", "name"):
        v = item.get(k)
        if isinstance(v, str) and v.strip() and v.strip() != model_id:
            display_name = v.strip()
            break

    owned_by = str(item.get("owned_by") or item.get("organization") or "").strip()
    description = str(item.get("description") or "").strip()
    created = _as_positive_int(item.get("created"), minimum=1)

    ctx_keys = (
        "context_length",
        "context_window",
        "context_window_tokens",
        "max_context_length",
        "max_model_len",
        "input_token_limit",
        "max_input_tokens",
        "n_ctx",
        "n_ctx_train",
    )
    out_keys = (
        "max_completion_tokens",
        "max_output_tokens",
        "output_token_limit",
        "max_tokens",
    )

    ctx_tokens = _extract_first_int(item, ctx_keys, minimum=1024)
    out_tokens = _extract_first_int(item, out_keys, minimum=64)

    # Check nested metadata dicts commonly returned by OpenRouter, llama.cpp, LM Studio, Ollama proxies
    for nested_key in ("top_provider", "meta", "metadata", "details", "limits", "architecture"):
        nested = item.get(nested_key)
        if isinstance(nested, dict):
            if ctx_tokens is None:
                ctx_tokens = _extract_first_int(nested, ctx_keys, minimum=1024)
            if out_tokens is None:
                out_tokens = _extract_first_int(nested, out_keys, minimum=64)

    if ctx_tokens is None:
        ctx_tokens = resolve_context_window(model_id)

    return DiscoveredModel(
        model_id=model_id,
        display_name=display_name,
        context_window_tokens=ctx_tokens,
        max_output_tokens=out_tokens,
        owned_by=owned_by,
        description=description,
        created=created,
        raw_details=dict(item),
    )


def _parse_anthropic_model_item(item: dict[str, Any]) -> DiscoveredModel | None:
    raw_id = item.get("id")
    if not isinstance(raw_id, str) or not raw_id.strip():
        return None
    model_id = raw_id.strip()
    display_name = str(item.get("display_name") or "").strip()
    description = str(item.get("description") or "").strip()

    ctx_tokens = _extract_first_int(
        item,
        ("max_input_tokens", "context_window", "context_length", "input_token_limit"),
        minimum=1024,
    )
    out_tokens = _extract_first_int(
        item,
        ("max_tokens", "max_output_tokens", "output_token_limit"),
        minimum=64,
    )
    if ctx_tokens is None:
        ctx_tokens = resolve_context_window(model_id)

    return DiscoveredModel(
        model_id=model_id,
        display_name=display_name,
        context_window_tokens=ctx_tokens,
        max_output_tokens=out_tokens,
        owned_by="anthropic",
        description=description,
        raw_details=dict(item),
    )


def _parse_gemini_model_item(item: dict[str, Any]) -> DiscoveredModel | None:
    raw_name = item.get("name") or item.get("id")
    if not isinstance(raw_name, str) or not raw_name.strip():
        return None
    model_id = raw_name.strip()
    if model_id.startswith("models/"):
        model_id = model_id[len("models/") :]
    if not model_id:
        return None

    display_name = str(item.get("displayName") or item.get("display_name") or "").strip()
    description = str(item.get("description") or "").strip()
    ctx_tokens = _extract_first_int(
        item,
        ("inputTokenLimit", "context_window", "context_length"),
        minimum=1024,
    )
    out_tokens = _extract_first_int(
        item,
        ("outputTokenLimit", "maxOutputTokens", "max_output_tokens"),
        minimum=64,
    )
    if ctx_tokens is None:
        ctx_tokens = resolve_context_window(model_id)

    return DiscoveredModel(
        model_id=model_id,
        display_name=display_name,
        context_window_tokens=ctx_tokens,
        max_output_tokens=out_tokens,
        owned_by="google",
        description=description,
        raw_details=dict(item),
    )


def parse_models_response(provider: ProviderType, payload: Any) -> list[DiscoveredModel]:
    """Parse a provider `/models` JSON payload into normalized DiscoveredModel entries."""
    raw_items: list[dict[str, Any]] = []
    if isinstance(payload, list):
        raw_items = [x for x in payload if isinstance(x, dict)]
    elif isinstance(payload, dict):
        if provider == "gemini" and isinstance(payload.get("models"), list):
            raw_items = [x for x in payload["models"] if isinstance(x, dict)]
        elif isinstance(payload.get("data"), list):
            raw_items = [x for x in payload["data"] if isinstance(x, dict)]
        elif isinstance(payload.get("models"), list):
            raw_items = [x for x in payload["models"] if isinstance(x, dict)]

    parsed: list[DiscoveredModel] = []
    seen: set[str] = set()

    if provider == "gemini":
        # Prefer models that explicitly advertise generateContent when supportedGenerationMethods is provided
        gen_items = [
            item
            for item in raw_items
            if not isinstance(item.get("supportedGenerationMethods"), list)
            or "generateContent" in item.get("supportedGenerationMethods", [])
        ]
        target_items = gen_items if gen_items else raw_items
        for item in target_items:
            entry = _parse_gemini_model_item(item)
            if entry is not None and entry.model_id not in seen:
                seen.add(entry.model_id)
                parsed.append(entry)
    elif provider == "anthropic":
        for item in raw_items:
            entry = _parse_anthropic_model_item(item)
            if entry is not None and entry.model_id not in seen:
                seen.add(entry.model_id)
                parsed.append(entry)
    else:
        for item in raw_items:
            entry = _parse_openai_model_item(item)
            if entry is not None and entry.model_id not in seen:
                seen.add(entry.model_id)
                parsed.append(entry)

    return parsed


def _origin_url(base_url: str) -> str:
    parts = urlsplit(base_url)
    return urlunsplit((parts.scheme, parts.netloc, "", "", ""))


async def _try_fetch_llamacpp_props_ctx(
    client: httpx.AsyncClient,
    base_url: str,
    headers: dict[str, str],
) -> int | None:
    """Best-effort query of llama.cpp's `/props` endpoint on loopback servers for n_ctx."""
    origin = _origin_url(base_url)
    if not origin:
        return None
    try:
        resp = await client.get(f"{origin}/props", headers=headers, timeout=3.0)
        if resp.status_code != 200:
            return None
        data = resp.json()
        if not isinstance(data, dict):
            return None
        gen = data.get("default_generation_settings")
        if isinstance(gen, dict):
            n_ctx = _as_positive_int(gen.get("n_ctx"), minimum=1024)
            if n_ctx is not None:
                return n_ctx
        return _as_positive_int(data.get("n_ctx"), minimum=1024)
    except Exception:
        return None


async def fetch_provider_models(
    *,
    provider: ProviderType,
    base_url: str,
    api_key: str = "",
    timeout_seconds: float = 20.0,
    http_transport: httpx.AsyncBaseTransport | None = None,
) -> list[DiscoveredModel]:
    """Fetch available models and their details from an OpenAI, Anthropic, or Gemini server."""
    clean_base = base_url.strip().rstrip("/")
    if not (clean_base.startswith("http://") or clean_base.startswith("https://")):
        raise ValueError("Base URL must start with http:// or https://")

    url = f"{clean_base}/models"
    headers: dict[str, str] = {"Accept": "application/json"}
    if provider == "openai":
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
    elif provider == "anthropic":
        headers["anthropic-version"] = ANTHROPIC_VERSION
        if api_key:
            headers["x-api-key"] = api_key
    elif provider == "gemini":
        if api_key:
            headers["x-goog-api-key"] = api_key
    else:
        raise ValueError(f"Unsupported provider protocol: {provider!r}")

    async with create_http_client(
        url,
        timeout_seconds=max(5.0, min(timeout_seconds, 60.0)),
        transport=http_transport,
    ) as client:
        response = await client.get(url, headers=headers)
        raise_for_status_with_detail(response)
        try:
            payload = response.json()
        except ValueError as exc:
            snippet = " ".join((response.text or "").split())[:240]
            detail = f" (body: {snippet})" if snippet else ""
            raise ValueError(f"Provider /models endpoint returned malformed JSON{detail}") from exc

        models = parse_models_response(provider, payload)

        # For local OpenAI-compatible servers (e.g. llama.cpp), fill missing n_ctx via /props
        if (
            provider == "openai"
            and models
            and is_loopback_url(clean_base)
            and any(m.context_window_tokens is None for m in models)
        ):
            props_ctx = await _try_fetch_llamacpp_props_ctx(client, clean_base, headers)
            if props_ctx is not None:
                for m in models:
                    if m.context_window_tokens is None:
                        m.context_window_tokens = props_ctx

    return models


def format_discovered_model_option(item: DiscoveredModel) -> str:
    """Format a single fetched model for a Select dropdown label."""
    parts: list[str] = []
    if item.context_window_tokens is not None:
        parts.append(f"{item.context_window_tokens:,} ctx")
    if item.max_output_tokens is not None:
        parts.append(f"{item.max_output_tokens:,} max out")
    if item.owned_by:
        parts.append(sanitize_terminal_text(item.owned_by))
    suffix = f"  ({' · '.join(parts)})" if parts else ""
    return f"{sanitize_terminal_text(item.model_id)}{suffix}"


def format_discovered_model_details(item: DiscoveredModel) -> str:
    """Format multi-line details summary for a fetched model inside SettingsModal."""
    lines = [f"Model ID: {sanitize_terminal_text(item.model_id)}"]
    if item.display_name and item.display_name != item.model_id:
        lines.append(f"Name: {sanitize_terminal_text(item.display_name)}")
    meta_parts: list[str] = []
    if item.context_window_tokens is not None:
        meta_parts.append(f"Context window: {item.context_window_tokens:,} tokens")
    else:
        meta_parts.append("Context window: not reported by API")
    if item.max_output_tokens is not None:
        meta_parts.append(f"Max output: {item.max_output_tokens:,} tokens")
    if item.owned_by:
        meta_parts.append(f"Owner: {sanitize_terminal_text(item.owned_by)}")
    lines.append(" · ".join(meta_parts))
    if item.description:
        clean_desc = " ".join(sanitize_terminal_text(item.description).split())
        if len(clean_desc) > 220:
            clean_desc = clean_desc[:217].rstrip() + "..."
        lines.append(f"Description: {clean_desc}")
    return "\n".join(lines)
