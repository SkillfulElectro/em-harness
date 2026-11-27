"""Harness-enforced security primitives for EM Harness."""

from em_harness.security.paths import PathSecurityError, canonicalize_workspace, resolve_within_workspace
from em_harness.security.policy import ImmutabilityError, SecurityPolicy
from em_harness.security.sanitizer import sanitize_terminal_text
from em_harness.security.secrets import SecretNotFoundError, SecretVault
from em_harness.security.staging import StagedChange, StagingBuffer, StagingReview

__all__ = [
    "ImmutabilityError",
    "PathSecurityError",
    "SecretNotFoundError",
    "SecretVault",
    "SecurityPolicy",
    "StagedChange",
    "StagingBuffer",
    "StagingReview",
    "canonicalize_workspace",
    "resolve_within_workspace",
    "sanitize_terminal_text",
]
