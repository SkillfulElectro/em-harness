"""Automatic ChatGPT-style chat title generation with fast local fallback."""

from __future__ import annotations

import asyncio
import re

from em_harness.llm.base import LLMProvider, extract_inline_think_tags
from em_harness.security.sanitizer import sanitize_terminal_text

TITLE_SYSTEM_PROMPT = (
    "You create concise, descriptive chat titles like ChatGPT. "
    "Given the opening message of a conversation, respond with ONLY a short title "
    "(3 to 6 words, maximum 55 characters). Do not include quotes, markdown, numbering, "
    "prefixes like 'Title:', or trailing punctuation."
)

_LEADING_PREFIX_RE = re.compile(
    r"^(?:title\s*:\s*|chat\s*title\s*:\s*|#+\s*|[-*•]\s*|\d+[.)]\s*)+",
    re.IGNORECASE,
)
_FILLER_LEAD_RE = re.compile(
    r"^(?:(?:hi|hello|hey)\s*[,!.:-]*\s*)?(?:please\s+|can you\s+|could you\s+|would you\s+|help me\s+)+",
    re.IGNORECASE,
)


def clean_generated_title(raw: str, *, max_len: int = 60) -> str:
    """Normalize raw LLM output into a clean single-line chat title."""
    if not raw:
        return ""
    _, remainder = extract_inline_think_tags(raw)
    text = sanitize_terminal_text(remainder).strip()
    if not text:
        return ""

    # Pick the first non-empty line
    first_line = ""
    for line in text.splitlines():
        candidate = line.strip()
        if candidate:
            first_line = candidate
            break
    if not first_line:
        return ""

    # Strip common prefixes and wrapping quotes/markdown
    cleaned = _LEADING_PREFIX_RE.sub("", first_line).strip()
    cleaned = cleaned.strip("\"'`*_~")
    cleaned = _LEADING_PREFIX_RE.sub("", cleaned).strip()
    cleaned = cleaned.strip("\"'`*_~")
    cleaned = " ".join(cleaned.split())
    cleaned = cleaned.rstrip(".:;,-")

    if not cleaned:
        return ""
    if len(cleaned) <= max_len:
        return cleaned
    truncated = cleaned[: max(10, max_len - 3)].rsplit(" ", 1)[0].strip()
    if not truncated:
        truncated = cleaned[: max(10, max_len - 3)].strip()
    return f"{truncated}..."


def derive_fallback_title(first_message: str, *, max_len: int = 60) -> str:
    """Build a readable local chat title when an LLM title call is unavailable or fails."""
    safe = sanitize_terminal_text(first_message).strip()
    if not safe:
        return "New chat"

    first_line = ""
    for line in safe.splitlines():
        stripped = line.strip()
        if stripped:
            first_line = stripped
            break
    if not first_line:
        return "New chat"

    # Strip code fence ticks and collapse whitespace
    candidate = first_line.lstrip("#>`*- ").strip()
    candidate = " ".join(candidate.split())
    trimmed = _FILLER_LEAD_RE.sub("", candidate).strip()
    if len(trimmed) >= 4:
        candidate = trimmed

    if candidate and candidate[0].islower():
        candidate = candidate[0].upper() + candidate[1:]

    candidate = candidate.rstrip(".!?;:")
    if not candidate:
        return "New chat"
    if len(candidate) <= max_len:
        return candidate
    cut = candidate[: max(10, max_len - 3)].rsplit(" ", 1)[0].strip()
    if not cut:
        cut = candidate[: max(10, max_len - 3)].strip()
    return f"{cut}..."


async def generate_chat_title(
    provider: LLMProvider | None,
    first_user_message: str,
    first_assistant_reply: str = "",
    *,
    timeout_seconds: float = 15.0,
) -> str:
    """Generate a concise ChatGPT-style title for a new chat, with safe local fallback."""
    fallback = derive_fallback_title(first_user_message)
    if provider is None:
        return fallback

    user_excerpt = sanitize_terminal_text(first_user_message).strip()[:600]
    if not user_excerpt:
        return fallback

    prompt_parts = [f"User message:\n{user_excerpt}"]
    reply_excerpt = sanitize_terminal_text(first_assistant_reply).strip()[:300]
    if reply_excerpt:
        prompt_parts.append(f"Assistant reply snippet:\n{reply_excerpt}")
    user_prompt = "\n\n".join(prompt_parts)

    try:
        raw_title = await asyncio.wait_for(
            provider.generate_title(
                system_prompt=TITLE_SYSTEM_PROMPT,
                user_prompt=user_prompt,
            ),
            timeout=max(1.0, timeout_seconds),
        )
    except Exception:
        return fallback

    cleaned = clean_generated_title(raw_title)
    return cleaned or fallback
