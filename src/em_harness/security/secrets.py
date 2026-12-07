"""Secret vault backed by OS keychain with an isolated 0600 fallback outside ~/.em-harness."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import secrets as _stdlib_secrets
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

    @property
    def vault_dir(self) -> Path:
        """Directory containing fallback vault files (strictly outside ~/.em-harness/)."""
        return self._fallback_path.parent

    def _keyring_module(self) -> Any | None:
        if not self._use_keyring:
            return None
        try:
            import keyring

            return keyring
        except Exception:
            return None

    def _ensure_vault_dir(self) -> None:
        self._fallback_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self._fallback_path.parent, 0o700)
        except OSError:
            pass

    @staticmethod
    def _atomic_write_private(path: Path, text: str) -> None:
        """Write a sensitive file with 0o600 permissions from creation and atomic os.replace."""
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(path.parent, 0o700)
        except OSError:
            pass
        tmp_path = path.parent / f".{path.name}.{os.getpid()}.{_stdlib_secrets.token_hex(6)}.tmp"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        fd = os.open(str(tmp_path), flags, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(text)
                fh.flush()
                os.fsync(fh.fileno())
            try:
                os.chmod(tmp_path, 0o600)
            except OSError:
                pass
            os.replace(tmp_path, path)
        except Exception:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    def _load_fallback(self) -> dict[str, str]:
        if not self._fallback_path.exists():
            return {}
        try:
            data = json.loads(self._fallback_path.read_text(encoding="utf-8"))
            return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_fallback(self, data: dict[str, str]) -> None:
        self._ensure_vault_dir()
        self._atomic_write_private(self._fallback_path, json.dumps(data, indent=2) + "\n")

    def _index_path(self) -> Path:
        return self._fallback_path.parent / "keys.index.json"

    def _record_key_name(self, key: str) -> None:
        idx = self._index_path()
        self._ensure_vault_dir()
        names = set(self.list_keys())
        names.add(key)
        self._atomic_write_private(idx, json.dumps(sorted(names), indent=2) + "\n")

    def _remove_key_name(self, key: str) -> None:
        idx = self._index_path()
        if not idx.exists():
            return
        names = [k for k in self.list_keys() if k != key]
        self._atomic_write_private(idx, json.dumps(sorted(names), indent=2) + "\n")

    def set_secret(self, key: str, value: str) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", key):
            raise ValueError(f"Invalid secret key name: {key!r}")
        self._known_values.add(value)
        kr = self._keyring_module()
        if kr is not None:
            try:
                kr.set_password(SERVICE_NAME, key, value)
                # Remove any stale plaintext fallback copy now that OS keyring holds the value
                fallback_data = self._load_fallback()
                if key in fallback_data:
                    del fallback_data[key]
                    self._save_fallback(fallback_data)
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
        if not re.fullmatch(r"[A-Za-z0-9_-]+", key):
            raise ValueError(f"Invalid secret key name: {key!r}")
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


_SENSITIVE_ENV_SUBSTRINGS: tuple[str, ...] = (
    "API_KEY",
    "APIKEY",
    "SECRET",
    "TOKEN",
    "PASSWORD",
    "PASSWD",
    "CREDENTIAL",
    "PRIVATE_KEY",
    "AUTH_KEY",
    "ACCESS_KEY",
)
_SENSITIVE_ENV_PREFIXES: tuple[str, ...] = (
    "AWS_",
    "OPENAI_",
    "ANTHROPIC_",
    "GEMINI_",
    "GOOGLE_API_",
    "AZURE_OPENAI_",
    "HF_",
    "HUGGINGFACE_",
    "GITHUB_",
    "GH_",
    "STRIPE_",
    "DATABASE_URL",
)
_PRESERVED_ENV_KEYS: frozenset[str] = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "USERNAME",
        "LOGNAME",
        "SHELL",
        "TERM",
        "COLORTERM",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "TZ",
        "TMP",
        "TEMP",
        "TMPDIR",
        "SYSTEMROOT",
        "COMSPEC",
        "PATHEXT",
        "WINDIR",
        "USERPROFILE",
        "APPDATA",
        "LOCALAPPDATA",
        "PROGRAMFILES",
        "PROGRAMFILES(X86)",
        "PYTHONPATH",
        "VIRTUAL_ENV",
        "CONDA_PREFIX",
        "NODE_PATH",
        "NPM_CONFIG_CACHE",
        "XDG_CONFIG_HOME",
        "XDG_CACHE_HOME",
        "XDG_DATA_HOME",
        "XDG_RUNTIME_DIR",
        "DISPLAY",
        "WAYLAND_DISPLAY",
        "SSH_AUTH_SOCK",
    }
)


def scrub_sensitive_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Return a copy of the environment with sensitive host credentials removed."""
    source = os.environ if base_env is None else base_env
    cleaned: dict[str, str] = {}
    for key, val in source.items():
        upper = key.upper()
        if upper in _PRESERVED_ENV_KEYS:
            cleaned[key] = val
            continue
        if any(sub in upper for sub in _SENSITIVE_ENV_SUBSTRINGS):
            continue
        if any(upper.startswith(pref) for pref in _SENSITIVE_ENV_PREFIXES):
            continue
        cleaned[key] = val
    return cleaned
