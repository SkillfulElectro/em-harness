"""Tests for SecretVault zero-secret configs and runtime redaction."""

from __future__ import annotations

from pathlib import Path

import pytest

from em_harness.config import ProviderSettings
from em_harness.security.secrets import SecretNotFoundError, SecretVault


def test_secret_resolution_and_redaction(tmp_path: Path) -> None:
    vault_file = tmp_path / "isolated-vault" / "secrets.json"
    vault = SecretVault(fallback_path=vault_file, use_keyring=False)

    vault.set_secret("OPENAI_API_KEY", "sk-live-super-secret-value-999")
    assert vault.list_keys() == ["OPENAI_API_KEY"]

    resolved = vault.resolve_text("Bearer ${secret:OPENAI_API_KEY}")
    assert resolved == "Bearer sk-live-super-secret-value-999"

    redacted = vault.redact("Error calling server with key sk-live-super-secret-value-999!")
    assert "sk-live-super-secret-value-999" not in redacted
    assert "[REDACTED_SECRET]" in redacted

    with pytest.raises(SecretNotFoundError):
        vault.resolve_text("${secret:MISSING_KEY}")


def test_provider_settings_forbid_raw_api_keys() -> None:
    with pytest.raises(ValueError, match="raw secrets are forbidden"):
        ProviderSettings(
            provider="openai",
            base_url="https://api.openai.com/v1",
            model="gpt-4o",
            api_key_ref="sk-raw-secret-key-should-fail",
        )

    valid = ProviderSettings(
        provider="gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta",
        model="gemini-2.5-pro",
        api_key_ref="${secret:GEMINI_API_KEY}",
    )
    assert valid.api_key_ref == "${secret:GEMINI_API_KEY}"
