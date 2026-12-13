"""Offline tests for full-conversation compaction (zero retention), atomic failure handling, and prompt caching."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from em_harness.history.store import ChatHistoryStore
from em_harness.llm.anthropic_compat import AnthropicCompatibleProvider
from em_harness.llm.base import (
    LLMProvider,
    LLMResponse,
    Message,
    ToolCall,
    ToolDefinition,
)
from em_harness.llm.caching import (
    canonicalize_tool_definitions,
    compute_static_prefix_hash,
    extract_cache_telemetry,
    format_cache_telemetry,
    normalize_system_prompt,
    serialize_tool_arguments,
)
from em_harness.llm.context import ContextCompactor, build_message_stats, format_message_stats
from em_harness.llm.gemini_compat import GeminiCompatibleProvider
from em_harness.llm.openai_compat import OpenAICompatibleProvider
from em_harness.security.secrets import SecretVault


class _StructuredSummaryProvider(LLMProvider):
    def __init__(self, summary_text: str) -> None:
        super().__init__(base_url="http://local", model="mock-compact", api_key="")
        self.summary_text = summary_text
        self.received_transcript = ""

    def build_request(
        self,
        *,
        system_prompt: str,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        return self.base_url, {}, {}

    def parse_response(self, payload: dict[str, Any]) -> LLMResponse:
        return LLMResponse(content="")

    async def complete(
        self,
        *,
        system_prompt: str,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        self.received_transcript = messages[0].content if messages else ""
        return LLMResponse(content=self.summary_text)


class _FailingProvider(LLMProvider):
    def __init__(self, *, empty_response: bool = False) -> None:
        super().__init__(base_url="http://local", model="mock-fail", api_key="")
        self.empty_response = empty_response

    def build_request(
        self,
        *,
        system_prompt: str,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        return self.base_url, {}, {}

    def parse_response(self, payload: dict[str, Any]) -> LLMResponse:
        return LLMResponse(content="")

    async def complete(
        self,
        *,
        system_prompt: str,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        if self.empty_response:
            return LLMResponse(content="   ")
        raise RuntimeError("Upstream compaction endpoint timed out")


@pytest.mark.asyncio
async def test_full_conversation_compaction_zero_retention_and_persistence(tmp_path: Path) -> None:
    vault = SecretVault(fallback_path=tmp_path / "vault.json", use_keyring=False)
    vault.set_secret("API_TOKEN", "tok-secret-xyz-12345")

    history_msgs = [
        Message(id="1", role="user", content="Build a Q3 revenue deck for Acme Corp."),
        Message(
            id="2",
            role="assistant",
            content="Inspecting Q3 spreadsheet...",
            tool_calls=[ToolCall(id="tc1", name="read_workbook", arguments={"path": "q3.xlsx"})],
        ),
        Message(id="3", role="tool", content='{"revenue": 4200000}', tool_call_id="tc1", tool_name="read_workbook"),
        Message(id="4", role="assistant", content="Q3 revenue is $4.2M. Ready to generate deck."),
        Message(id="5", role="user", content="Also include APAC growth at 18% and keep token tok-secret-xyz-12345 private."),
        Message(id="6", role="assistant", content="Understood. Will include APAC +18%."),
    ]
    provider = _StructuredSummaryProvider(
        "## Primary Goal & Active Requirements\n- Build Q3 revenue deck for Acme Corp ($4.2M, APAC +18%).\n"
        "## Key Decisions, Constraints & User Preferences\n- Keep tok-secret-xyz-12345 private.\n"
        "## Files, Artifacts & Tool Outcomes\n- Read q3.xlsx (revenue: 4,200,000).\n"
        "## Open Tasks & Next Steps\n- Generate presentation."
    )
    compactor = ContextCompactor(threshold_ratio=0.80)
    new_msgs, result = await compactor.compact(
        provider=provider,
        system_prompt="System prompt",
        messages=history_msgs,
        vault=vault,
        force=True,
    )

    # Zero recent raw messages retained; ENTIRE conversation replaced by 1 structured summary
    assert result.compacted is True
    assert result.messages_compacted == 6
    assert result.messages_preserved == 0
    assert len(new_msgs) == 1
    assert new_msgs[0].role == "assistant"
    assert new_msgs[0].content.startswith("[COMPACTED CONTEXT SUMMARY (6 earlier turns)]")
    assert "APAC +18%" in new_msgs[0].content
    assert "tok-secret-xyz-12345" not in new_msgs[0].content
    assert "[REDACTED_SECRET]" in new_msgs[0].content
    # All turns including the final turn were fed into the summarizer transcript
    assert "Understood. Will include APAC +18%." in provider.received_transcript

    # Persist compacted state and verify across reload
    store = ChatHistoryStore(tmp_path / ".em-harness")
    sid = store.create_session(mode="documents").session_id
    store.rewrite_session(sid, new_msgs, mode="documents")
    reloaded = store.load_messages(sid)
    assert len(reloaded) == 1
    assert reloaded[0].content == new_msgs[0].content


@pytest.mark.asyncio
async def test_compaction_atomic_failure_preserves_original_conversation() -> None:
    original = [
        Message(id="m1", role="user", content="Keep this exact history intact."),
        Message(id="m2", role="assistant", content="Important architectural decision."),
    ]
    compactor = ContextCompactor()

    # Provider exception -> atomic rollback, original conversation untouched
    res_msgs, res = await compactor.compact(
        provider=_FailingProvider(empty_response=False),
        system_prompt="System",
        messages=original,
        force=True,
    )
    assert res.compacted is False
    assert "timed out" in res.error
    assert res_msgs == original

    # Empty provider summary -> atomic rollback, original conversation untouched
    res_msgs2, res2 = await compactor.compact(
        provider=_FailingProvider(empty_response=True),
        system_prompt="System",
        messages=original,
        force=True,
    )
    assert res2.compacted is False
    assert res2.error != ""
    assert res_msgs2 == original


def test_prompt_caching_deterministic_prefix_and_canonical_tool_sorting() -> None:
    tool_b = ToolDefinition(
        name="zeta_tool",
        description="Second tool",
        input_schema={"type": "object", "properties": {"z": {"type": "string"}, "a": {"type": "integer"}}},
    )
    tool_a = ToolDefinition(
        name="alpha_tool",
        description="First tool",
        input_schema={"type": "object", "properties": {"b": {"type": "boolean"}, "a": {"type": "string"}}},
    )

    # Shuffled tool order and shuffled parameter keys produce identical canonical list & static prefix hash
    canon_1 = canonicalize_tool_definitions([tool_b, tool_a])
    canon_2 = canonicalize_tool_definitions([tool_a, tool_b])
    assert [t.name for t in canon_1] == ["alpha_tool", "zeta_tool"]
    assert json.dumps([t.input_schema for t in canon_1]) == json.dumps([t.input_schema for t in canon_2])

    sys_crlf = "You are EM Harness.\r\nBe precise.\r\n"
    sys_lf = "You are EM Harness.\nBe precise.\n"
    assert normalize_system_prompt(sys_crlf) == normalize_system_prompt(sys_lf)
    assert compute_static_prefix_hash(sys_crlf, [tool_b, tool_a]) == compute_static_prefix_hash(
        sys_lf, [tool_a, tool_b]
    )

    # Tool argument serialization is key-sorted and byte-identical
    assert serialize_tool_arguments({"b": 2, "a": 1}) == serialize_tool_arguments({"a": 1, "b": 2})

    # OpenAI payload static prefix (system message + tools) is identical across turns as messages grow
    oai = OpenAICompatibleProvider(base_url="https://api.openai.com/v1", model="gpt-4o", api_key="k")
    _, _, p1 = oai.build_request(
        system_prompt=sys_lf,
        messages=[Message(role="user", content="Turn 1")],
        tools=[tool_b, tool_a],
    )
    _, _, p2 = oai.build_request(
        system_prompt=sys_crlf,
        messages=[
            Message(role="user", content="Turn 1"),
            Message(role="assistant", content="Reply 1"),
            Message(role="user", content="Turn 2"),
        ],
        tools=[tool_a, tool_b],
    )
    assert p1["messages"][0] == p2["messages"][0]
    assert json.dumps(p1["tools"]) == json.dumps(p2["tools"])


@pytest.mark.asyncio
async def test_anthropic_cache_control_breakpoints_and_safe_fallback() -> None:
    anth = AnthropicCompatibleProvider(
        base_url="https://api.anthropic.com/v1",
        model="claude-sonnet-4",
        api_key="k",
        force_prompt_caching=True,
    )
    tools = [
        ToolDefinition(name="tool_b", description="B", input_schema={"type": "object", "properties": {}}),
        ToolDefinition(name="tool_a", description="A", input_schema={"type": "object", "properties": {}}),
    ]
    msgs = [
        Message(role="user", content="Turn 1"),
        Message(role="assistant", content="Reply 1"),
        Message(role="user", content="Turn 2"),
    ]
    _, _, payload = anth.build_request(
        system_prompt="Detailed static system prompt rules for caching.",
        messages=msgs,
        tools=tools,
    )
    # System prompt becomes a cacheable block array
    assert isinstance(payload["system"], list)
    assert payload["system"][-1]["cache_control"] == {"type": "ephemeral"}
    # Tools are deterministically sorted and final tool carries cache_control
    assert [t["name"] for t in payload["tools"]] == ["tool_a", "tool_b"]
    assert payload["tools"][-1]["cache_control"] == {"type": "ephemeral"}
    # Fallback payloads strip cache_control cleanly for strict Anthropic-compatible endpoints
    fallbacks = anth._fallback_payloads(payload)
    assert any("cache_control" not in json.dumps(fb) for fb in fallbacks)


@pytest.mark.asyncio
async def test_real_provider_cache_telemetry_parsing_and_no_fabrication() -> None:
    # 1. OpenAI cached_tokens parsing
    oai_transport = httpx.MockTransport(
        lambda req: httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 1000,
                    "completion_tokens": 50,
                    "prompt_tokens_details": {"cached_tokens": 800},
                },
            },
        )
    )
    oai = OpenAICompatibleProvider(
        base_url="https://api.openai.com/v1", model="gpt-4o", api_key="k", http_transport=oai_transport
    )
    oai_resp = await oai.complete(system_prompt="sys", messages=[Message(role="user", content="hi")])
    assert oai_resp.usage["cache_read_tokens"] == 800
    assert oai_resp.usage["uncached_input_tokens"] == 200
    oai_tel = extract_cache_telemetry(oai_resp.usage)
    assert bool(oai_tel) is True
    assert oai_tel["cache_hit_ratio"] == pytest.approx(0.8, rel=1e-3)
    assert "80% hit" in format_cache_telemetry(oai_tel)

    # 2. Anthropic cache_read_input_tokens & cache_creation_input_tokens parsing
    anth_transport = httpx.MockTransport(
        lambda req: httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "usage": {
                    "input_tokens": 100,
                    "output_tokens": 40,
                    "cache_read_input_tokens": 900,
                    "cache_creation_input_tokens": 200,
                },
            },
        )
    )
    anth = AnthropicCompatibleProvider(
        base_url="https://api.anthropic.com/v1",
        model="claude-sonnet-4",
        api_key="k",
        http_transport=anth_transport,
    )
    anth_resp = await anth.complete(system_prompt="sys", messages=[Message(role="user", content="hi")])
    assert anth_resp.usage["cache_read_tokens"] == 900
    assert anth_resp.usage["cache_creation_tokens"] == 200
    stats = build_message_stats(role="assistant", content="ok", usage=anth_resp.usage)
    formatted = format_message_stats(stats)
    assert "Cache:" in formatted and "900" in formatted

    # 3. Gemini cachedContentTokenCount parsing
    gem_transport = httpx.MockTransport(
        lambda req: httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}],
                "usageMetadata": {
                    "promptTokenCount": 500,
                    "candidatesTokenCount": 30,
                    "cachedContentTokenCount": 350,
                },
            },
        )
    )
    gem = GeminiCompatibleProvider(
        base_url="https://generativelanguage.googleapis.com/v1beta",
        model="gemini-2.5-pro",
        api_key="k",
        http_transport=gem_transport,
    )
    gem_resp = await gem.complete(system_prompt="sys", messages=[Message(role="user", content="hi")])
    assert gem_resp.usage["cache_read_tokens"] == 350

    # 4. Strict non-fabrication when provider returns NO cache fields
    plain_usage = {"prompt_tokens": 250, "completion_tokens": 40}
    plain_tel = extract_cache_telemetry(plain_usage)
    assert plain_tel == {}
    assert format_cache_telemetry(plain_tel) == ""
    plain_stats = build_message_stats(role="assistant", content="ok", usage=plain_usage)
    assert "Cache:" not in format_message_stats(plain_stats)
