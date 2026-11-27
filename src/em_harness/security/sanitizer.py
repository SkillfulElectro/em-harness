"""Terminal output sanitizer preventing ANSI/OSC escape injection and modal spoofing."""

from __future__ import annotations

import re

# OSC: ESC ] ... (BEL or ST)  — blocks OSC 0/2 title spoofing, OSC 8 hyperlinks, OSC 52 clipboard
_OSC_RE = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)?")
# DCS / SOS / PM / APC: ESC [P X ^ _] ... ST
_DCS_APC_RE = re.compile(r"\x1b[PX^_].*?(?:\x1b\\|$)", re.DOTALL)
# CSI: ESC [ params intermediates final  (including 8-bit 0x9b CSI)
_CSI_RE = re.compile(r"(?:\x1b\[|\x9b)[0-?]*[ -/]*[@-~]")
# Two-byte ESC sequences
_ESC_2BYTE_RE = re.compile(r"\x1b[@-Z\\-_]")
# C0/C1 control characters except \n and \t (strip \r to prevent line overwrite spoofing)
_CTRL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def sanitize_terminal_text(text: str) -> str:
    """Strip raw ANSI, OSC, DCS, and dangerous C0/C1 control sequences from untrusted text.

    Must be applied to all LLM completions, custom tool outputs, and MCP server responses
    prior to rendering in the TUI.
    """
    if not text:
        return ""
    cleaned = text.replace("\r\n", "\n").replace("\r", "")
    cleaned = _OSC_RE.sub("", cleaned)
    cleaned = _DCS_APC_RE.sub("", cleaned)
    cleaned = _CSI_RE.sub("", cleaned)
    cleaned = _ESC_2BYTE_RE.sub("", cleaned)
    cleaned = _CTRL_RE.sub("", cleaned)
    return cleaned
