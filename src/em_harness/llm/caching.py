"""Prompt-caching prefix optimization and provider cache telemetry utilities.

Design goals:
  1. Keep static system instructions and tool definitions deterministically ordered and
     free of volatile metadata (timestamps, random IDs) so consecutive requests share an
     identical, cache-hit-friendly prefix.
  2. Never fabricate cache statistics when a provider does not expose them.
  3. Keep dynamic conversation turns at the end of the request payload so edits/deletions
     only invalidate turns at or after the modified index, leaving the static prefix intact.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
from typing import Any

from em_harness.llm.base import ToolDefinition


def normalize_system_prompt(system_prompt: str) -> str:
    """Normalize line endings cleanly without injecting volatile metadata."""
    if not system_prompt:
        return ""
    return system_prompt.replace("\r\n", "\n").replace("\r", "\n")


def canonicalize_json_value(value: Any) -> Any:
    """Recursively sort dictionary keys for deterministic JSON serialization."""
    if isinstance(value, dict):
        return {k: canonicalize_json_value(value[k]) for k in sorted(value.keys())}
    if isinstance(value, list):
        return [canonicalize_json_value(item) for item in value]
    return value


def canonicalize_tool_definitions(
    tools: Sequence[ToolDefinition] | None,
) -> list[ToolDefinition]:
    """Return a deterministically ordered copy of ``tools`` with sorted JSON schemas.

    Sorting tools by ``name`` and sorting schema keys guarantees byte-identical tool
    prefixes across requests and restarts, maximizing provider-side prompt cache hits.
    """
    if not tools:
        return []
    ordered = sorted(tools, key=lambda td: td.name)
    return [
        ToolDefinition(
            name=td.name,
            description=td.description.replace("\n", "\n").replace("\n", "\n"),
            input_schema=canonicalize_json_value(td.input_schema),
        )
        for td in ordered
    ]


def serialize_tool_arguments(arguments: Mapping[str, Any] | None) -> str:
    """Serialize tool call arguments deterministically with sorted keys."""
    canonical = canonicalize_json_value(dict(arguments or {}))
    return json.dumps(canonical, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def compute_static_prefix_hash(
    system_prompt: str,
    tools: Sequence[ToolDefinition] | None = None,
) -> str:
    """Compute a SHA-256 fingerprint of the static prompt prefix (system prompt + tools)."""
    norm_sys = normalize_system_prompt(system_prompt)
    canon_tools = [
        {
            "name": td.name,
            "description": td.description,
            "input_schema": td.input_schema,
        }
        for td in canonicalize_tool_definitions(tools)
    ]
    blob = json.dumps(
        {"system_prompt": norm_sys, "tools": canon_tools},
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def extract_cache_telemetry(usage: Mapping[str, Any] | None) -> dict[str, Any]:
    """Extract normalized cache telemetry ONLY when reported by the provider.

    Returns an empty dict when no provider cache metrics are present (never fabricates).
    """
    if not usage:
        return {}

    has_read = isinstance(usage.get("cache_read_tokens"), int)
    has_creation = isinstance(usage.get("cache_creation_tokens"), int)
    has_uncached = isinstance(usage.get("uncached_input_tokens"), int)
    if not (has_read or has_creation or has_uncached):
        return {}

    cache_read = max(0, int(usage.get("cache_read_tokens", 0) or 0))
    cache_creation = max(0, int(usage.get("cache_creation_tokens", 0) or 0))
    prompt_total = max(0, int(usage.get("prompt_tokens", 0) or 0))

    if has_uncached:
        uncached = max(0, int(usage["uncached_input_tokens"]))
    elif prompt_total > 0:
        uncached = max(0, prompt_total - cache_read - cache_creation)
    else:
        uncached = 0

    denom = prompt_total if prompt_total > 0 else (cache_read + cache_creation + uncached)
    hit_ratio = round((cache_read / denom), 4) if denom > 0 else 0.0

    result: dict[str, Any] = {
        "cache_read_tokens": cache_read,
        "uncached_input_tokens": uncached,
        "cache_hit_ratio": hit_ratio,
    }
    if has_creation or cache_creation > 0:
        result["cache_creation_tokens"] = cache_creation
    return result


def format_cache_telemetry(stats: Mapping[str, Any] | None) -> str:
    """Format provider-reported cache telemetry for UI display, or empty string if absent."""
    if not stats:
        return ""
    if (
        "cache_read_tokens" not in stats
        and "cache_creation_tokens" not in stats
        and "uncached_input_tokens" not in stats
    ):
        return ""
    read_tok = int(stats.get("cache_read_tokens", 0) or 0)
    write_tok = int(stats.get("cache_creation_tokens", 0) or 0)
    uncached_tok = int(stats.get("uncached_input_tokens", 0) or 0)
    ratio = float(stats.get("cache_hit_ratio", 0.0) or 0.0)
    pct = ratio * 100.0
    parts = [f"read {read_tok:,}"]
    if "cache_creation_tokens" in stats or write_tok > 0:
        parts.append(f"write {write_tok:,}")
    parts.append(f"uncached {uncached_tok:,}")
    return f"Cache: {' / '.join(parts)} ({pct:.0f}% hit)"
