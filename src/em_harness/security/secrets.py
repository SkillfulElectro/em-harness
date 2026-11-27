"""Secret vault backed by OS keychain with an isolated 0600 fallback outside ~/.em-harness."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

SECRET_PLACEHOLDER_RE = re.compile(r"\$\{secret:([A-Za-z0-9_-]+)\}")
SERVICE_NAME = "em-harness-secrets"


class SecretNotFoundError(KeyError):
    """Raised when a referenced ${secret:KEY_NAME} placeholder does not exist in the vault."""


class SecretVault:
    """Manages API keys and MCP tokens without ever storing raw values in config files."""

    def __init__(
        self,
        *,
        fallback_path: Path | None = None,
        use_keyring: bool = True,
    ) -> None:
        # Fallback MUST live outside ~/.em-harness/ so the agent config repo never contains secrets.
        self._fallback_path = (
            fallback_path or (Path.home() / ".em-harness-vault" / "secrets.json")
        ).expanduser().resolve()
        self._use_keyring = use_keyring
        self._known_values: set[str] = set()

    def _keyring_module(self) -> Any | None:
        if not self._use_keyring:
            return None
        try:
            import keyring

            return keyring
        except Exception:
            return None

    def _load_fallback(self) -> dict[str, str]:
        if not self._fallback_path.exists():
            return {}
        try:
            data = json.loads(self._fallback_path.read_text(encoding="utf-8"))
            return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_fallback(self, data: dict[str, str]) -> None:
        self._fallback_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self._fallback_path.parent, 0o700)
        except OSError:
            pass
        self._fallback_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        try:
            os.chmod(self._fallback_path, 0o600)
        except OSError:
            pass

    def _index_path(self) -> Path:
        return self._fallback_path.parent / "keys.index.json"

    def _record_key_name(self, key: str) -> None:
        idx = self._index_path()
        idx.parent.mkdir(parents=True, exist_ok=True)
        names = set(self.list_keys())
        names.add(key)
        idx.write_text(json.dumps(sorted(names), indent=2) + "\n", encoding="utf-8")

    def _remove_key_name(self, key: str) -> None:
        idx = self._index_path()
        if not idx.exists():
            return
        names = [k for k in self.list_keys() if k != key]
        idx.write_text(json.dumps(sorted(names), indent=2) + "\n", encoding="utf-8")

    def set_secret(self, key: str, value: str) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", key):
            raise ValueError(f"Invalid secret key name: {key!r}")
        self._known_values.add(value)
        kr = self._keyring_module()
        if kr is not None:
            try:
                kr.set_password(SERVICE_NAME, key, value)
                self._record_key_name(key)
                return
            except Exception:
                pass
        data = self._load_fallback()
        data[key] = value
        self._save_fallback(data)
        self._record_key_name(key)

    def get_secret(self, key: str) -> str:
        kr = self._keyring_module()
        if kr is not None:
            try:
                val = kr.get_password(SERVICE_NAME, key)
                if val is not None:
                    self._known_values.add(val)
                    return val
            except Exception:
                pass
        data = self._load_fallback()
        if key in data:
            val = data[key]
            self._known_values.add(val)
            return val
        raise SecretNotFoundError(
            f"Secret {key!r} is not configured. Run: em-harness secret set {key}"
        )

    def delete_secret(self, key: str) -> bool:
        removed = False
        kr = self._keyring_module()
        if kr is not None:
            try:
                kr.delete_password(SERVICE_NAME, key)
                removed = True
            except Exception:
                pass
        data = self._load_fallback()
        if key in data:
            del data[key]
            self._save_fallback(data)
            removed = True
        self._remove_key_name(key)
        return removed

    def list_keys(self) -> list[str]:
        keys: set[str] = set(self._load_fallback().keys())
        idx = self._index_path()
        if idx.exists():
            try:
                stored = json.loads(idx.read_text(encoding="utf-8"))
                if isinstance(stored, list):
                    keys.update(str(item) for item in stored)
            except Exception:
                pass
        return sorted(keys)

    def resolve_text(self, text: str) -> str:
        """Resolve all ${secret:KEY_NAME} placeholders strictly in memory."""

        def _replace(match: re.Match[str]) -> str:
            key = match.group(1)
            return self.get_secret(key)

        return SECRET_PLACEHOLDER_RE.sub(_replace, text)

    def resolve_mapping(self, mapping: dict[str, str]) -> dict[str, str]:
        return {k: self.resolve_text(v) for k, v in mapping.items()}

    def redact(self, text: str) -> str:
        """Scrub any vaulted secret values before logging or returning text to an LLM."""
        redacted = text
        all_values = set(self._known_values)
        all_values.update(self._load_fallback().values())
        for secret_val in sorted(all_values, key=len, reverse=True):
            if secret_val and len(secret_val) >= 4:
                redacted = redacted.replace(secret_val, "[REDACTED_SECRET]")
        return redacted
