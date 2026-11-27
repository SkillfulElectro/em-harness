"""Tests for OpenAI, Anthropic, and Gemini compatible LLM server adapters."""

from __future__ import annotations

from em_harness.llm.anthropic_compat import AnthropicCompatibleProvider
from em_harness.llm.base import Message, ToolDefinition
from em_harness.llm.gemini_compat import GeminiCompatibleProvider
from em_harness.llm.openai_compat import OpenAICompatibleProvider

SAMPLE_TOOL = ToolDefinition(
    name="request_mode_switch",
    description="Request switching mode",
    input_schema={"type": "object", "properties": {"target_mode": {"type": "string"}}},
)


def test_openai_compatible_request_and_response() -> None:
    provider = OpenAICompatibleProvider(
        base_url="http://localhost:11434/v1/",
        model="qwen2.5-coder",
        api_key="sk-test",
    )
    url, headers, payload = provider.build_request(
        system_prompt="Be concise.",
        messages=[Message(role="user", content="Hello")],
        tools=[SAMPLE_TOOL],
    )
    assert url == "http://localhost:11434/v1/chat/completions"
    assert headers["Authorization"] == "Bearer sk-test"
    assert payload["messages"][0] == {"role": "system", "content": "Be concise."}
    assert payload["tools"][0]["function"]["name"] == "request_mode_switch"

    parsed = provider.parse_response(
        {
            "model": "qwen2.5-coder",
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": "Switching now.",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "request_mode_switch",
                                    "arguments": '{"target_mode": "customization"}',
                                },
                            }
                        ],
                    },
                }
            ],
        }
    )
    assert parsed.content == "Switching now."
    assert parsed.tool_calls[0].arguments == {"target_mode": "customization"}


def test_anthropic_compatible_request_and_response() -> None:
    provider = AnthropicCompatibleProvider(
        base_url="https://api.anthropic.com/v1",
        model="claude-sonnet-4-20250514",
        api_key="sk-ant-test",
    )
    url, headers, payload = provider.build_request(
        system_prompt="System rules.",
        messages=[Message(role="user", content="Hi")],
        tools=[SAMPLE_TOOL],
    )
    assert url == "https://api.anthropic.com/v1/messages"
    assert headers["x-api-key"] == "sk-ant-test"
    assert headers["anthropic-version"] == "2023-06-01"
    assert payload["system"] == "System rules."

    parsed = provider.parse_response(
        {
            "model": "claude-sonnet-4-20250514",
            "stop_reason": "tool_use",
            "content": [
                {"type": "text", "text": "Requesting switch."},
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "request_mode_switch",
                    "input": {"target_mode": "research"},
                },
            ],
        }
    )
    assert parsed.content == "Requesting switch."
    assert parsed.tool_calls[0].name == "request_mode_switch"
    assert parsed.tool_calls[0].arguments == {"target_mode": "research"}


def test_gemini_compatible_request_uses_header_not_query_param() -> None:
    provider = GeminiCompatibleProvider(
        base_url="https://generativelanguage.googleapis.com/v1beta",
        model="gemini-2.5-pro",
        api_key="AIza-test-key",
    )
    url, headers, payload = provider.build_request(
        system_prompt="Stay safe.",
        messages=[Message(role="user", content="Check status")],
        tools=[SAMPLE_TOOL],
    )
    assert url == "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent"
    assert "AIza-test-key" not in url
    assert headers["x-goog-api-key"] == "AIza-test-key"
    assert payload["systemInstruction"]["parts"][0]["text"] == "Stay safe."
    assert payload["tools"][0]["functionDeclarations"][0]["name"] == "request_mode_switch"

    parsed = provider.parse_response(
        {
            "modelVersion": "gemini-2.5-pro",
            "candidates": [
                {
                    "finishReason": "STOP",
                    "content": {
                        "parts": [
                            {"text": "All nominal."},
                            {
                                "functionCall": {
                                    "name": "request_mode_switch",
                                    "args": {"target_mode": "customization"},
                                }
                            },
                        ]
                    },
                }
            ],
        }
    )
    assert parsed.content == "All nominal."
    assert parsed.tool_calls[0].name == "request_mode_switch"
    assert parsed.tool_calls[0].arguments == {"target_mode": "customization"}
