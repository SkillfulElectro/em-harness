"""Mandatory harness-enforced immutability and access-control policy."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

IMMUTABLE_MODES: frozenset[str] = frozenset({"base", "customization", "agent", "documents", "explorer", "manager", "freehand"})
VALID_MODE_NAME_RE = re.compile(r"^[a-z][a-z0-9_-]{1,31}$")
ALLOWED_MODE_SUBPATHS: tuple[str, ...] = (
    "system_prompt.md",
    "mode.json",
    "mcpservers.json",
    "skills/",
    "tools/",
)


class ImmutabilityError(PermissionError):
    """Raised when customization mode tries to read or modify a protected target."""


class SecurityPolicy:
    """Enforces mode immutability and prevents self-modification of harness internals."""

    def __init__(self, harness_home: Path, vault_dir: Path | None = None) -> None:
        self.harness_home = Path(os.path.realpath(harness_home))
        self.modes_dir = self.harness_home / "modes"
        self.vault_dir = Path(
            os.path.realpath(vault_dir or (Path.home() / ".em-harness-vault"))
        )
        self.package_root = Path(os.path.realpath(Path(__file__).resolve().parent.parent))
        self.executable_path = Path(os.path.realpath(sys.executable))

    def validate_target_mode_name(self, mode_name: str) -> str:
        cleaned = mode_name.strip().lower()
        if cleaned in IMMUTABLE_MODES:
            raise ImmutabilityError(
                f"Mode {cleaned!r} is immutable and strictly protected from customization."
            )
        if not VALID_MODE_NAME_RE.fullmatch(cleaned):
            raise ValueError(
                f"Invalid mode name {mode_name!r}. Use lowercase letters, digits, '-' or '_' (2-32 chars)."
            )
        return cleaned

    def assert_customization_target_allowed(self, mode_name: str, relative_file: str) -> Path:
        """Verify that customization mode may read or stage a change to the given mode file."""
        safe_mode = self.validate_target_mode_name(mode_name)
        if "\x00" in relative_file:
            raise ImmutabilityError("Null byte not permitted in target path.")

        raw_norm = relative_file.replace("\\", "/").strip()
        if not raw_norm or raw_norm.endswith("/"):
            raise ImmutabilityError(
                f"Customization target must be a file path, not a directory: {relative_file!r}."
            )
        norm = raw_norm.lstrip("/")
        parts = [p for p in norm.split("/") if p]
        if not parts or any(p in {".", ".."} for p in parts):
            raise ImmutabilityError(f"Path traversal blocked in customization target: {relative_file!r}")
        norm = "/".join(parts)

        allowed = (
            norm in {"system_prompt.md", "mode.json", "mcpservers.json"}
            or (parts[0] in {"skills", "tools"} and len(parts) >= 2)
        )
        if not allowed:
            raise ImmutabilityError(
                f"Customization may only target mode config/prompt/mcp/skills/tools, not {relative_file!r}."
            )

        mode_root = Path(os.path.realpath(self.modes_dir / safe_mode))
        target = Path(os.path.realpath(mode_root / norm))

        try:
            target.relative_to(mode_root)
        except ValueError as exc:
            raise ImmutabilityError(f"Target escapes mode directory: {relative_file!r}") from exc

        self._assert_not_protected_system_path(target)
        return target

    def assert_path_not_protected(self, candidate: Path) -> None:
        resolved = Path(os.path.realpath(candidate))
        self._assert_not_protected_system_path(resolved)

    def _assert_not_protected_system_path(self, resolved: Path) -> None:
        protected_roots = [
            self.vault_dir,
            self.package_root,
            self.harness_home / ".git",
            self.harness_home / "settings.json",
            self.harness_home / "mode_overrides.json",
            self.harness_home / "sessions",
            self.modes_dir / "base",
            self.modes_dir / "customization",
            self.modes_dir / "agent",
            self.modes_dir / "documents",
            self.modes_dir / "explorer",
        ]
        for root in protected_roots:
            canon = Path(os.path.realpath(root))
            if resolved == canon or canon in resolved.parents:
                raise ImmutabilityError(
                    f"Access denied: {resolved} is inside a protected harness or immutable boundary."
                )
        if resolved == self.executable_path:
            raise ImmutabilityError("Access denied: harness binary is immutable.")
