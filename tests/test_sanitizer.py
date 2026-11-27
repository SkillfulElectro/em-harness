"""Tests for ANSI/OSC/DCS TUI output sanitization."""

from __future__ import annotations

from em_harness.security.sanitizer import sanitize_terminal_text


def test_strips_ansi_osc_clipboard_and_spoofing_sequences() -> None:
    malicious = (
        "\x1b[31mFAKE APPROVED\x1b[0m\n"
        "\x1b]52;c;cHduZWQ=\x07"
        "\x1b]8;;https://evil.example\x1b\\Click\x1b]8;;\x1b\\\n"
        "safe\roverwrite"
    )
    cleaned = sanitize_terminal_text(malicious)
    assert "\x1b" not in cleaned
    assert "\x07" not in cleaned
    assert "\r" not in cleaned
    assert "FAKE APPROVED" in cleaned
    assert "Click" in cleaned
    assert "safeoverwrite" in cleaned
