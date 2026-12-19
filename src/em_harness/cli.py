"""Command-line entrypoint for EM Harness."""

from __future__ import annotations

import argparse
import getpass
import sys
from pathlib import Path
from typing import Any

from em_harness import __version__
from em_harness.config import (
    DEFAULT_ENDPOINTS,
    DEFAULT_MODELS,
    DEFAULT_PROVIDER_NAMES,
    DEFAULT_SECRETS,
    HarnessSettings,
    ModelEntry,
    ProviderProfile,
    ProviderSettings,
    get_harness_home,
    load_settings,
    save_settings,
    slugify_provider_id,
)
from em_harness.llm.context import resolve_context_window
from em_harness.modes.manager import ModeManager
from pydantic import ValidationError

from em_harness.security.approval import APPROVAL_POLICY_LABELS
from em_harness.security.paths import PathSecurityError, canonicalize_workspace
from em_harness.security.sanitizer import sanitize_terminal_text
from em_harness.security.secrets import SecretVault
from em_harness.versioning.git_store import DulwichConfigStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="em-harness",
        description="EM Harness — cross-platform, self-evolving, multi-mode AI Agent TUI.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"em-harness {__version__}",
    )
    parser.add_argument(
        "--workspace",
        type=str,
        default=None,
        help="Workspace directory mapped to ${workspace} (defaults to current working directory).",
    )
    parser.add_argument(
        "--harness-home",
        type=str,
        default=None,
        help="Override ~/.em-harness directory location.",
    )
    parser.add_argument(
        "--session",
        type=str,
        default=None,
        help="Resume a saved chat session ID in the TUI.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default=None,
        help="Initial mode to open in TUI (e.g., base, agent, manager, documents, explorer, customization, or a custom mode).",
    )
    parser.add_argument(
        "--workspace-image",
        type=str,
        default=None,
        help="Daemonless OCI workspace image (e.g. 'ubuntu:24.04' or imported image name; zero Docker required).",
    )
    parser.add_argument(
        "--workspace-mount-mode",
        choices=["isolated", "bind"],
        default="isolated",
        help="OCI workspace mount mode: 'isolated' CoW copy (default) or 'bind' host directory.",
    )

    subparsers = parser.add_subparsers(dest="command")

    # Secret management subcommands
    secret_parser = subparsers.add_parser("secret", help="Manage vaulted API keys and tokens")
    secret_sub = secret_parser.add_subparsers(dest="secret_action", required=True)

    secret_set = secret_sub.add_parser("set", help="Store a secret in keychain / isolated vault")
    secret_set.add_argument("key", help="Secret key name referenced as ${secret:KEY}")
    secret_set.add_argument("--value", default=None, help="Optional value (omitting prompts securely)")

    secret_sub.add_parser("list", help="List configured secret key names (never values)")

    secret_del = secret_sub.add_parser("delete", help="Delete a stored secret")
    secret_del.add_argument("key", help="Secret key name to delete")

    # Provider configuration subcommands
    provider_parser = subparsers.add_parser(
        "provider", help="Configure OpenAI, Anthropic, or Gemini compatible LLM server"
    )
    provider_sub = provider_parser.add_subparsers(dest="provider_action", required=True)
    provider_sub.add_parser("show", help="Show active provider configuration")
    provider_sub.add_parser(
        "list",
        help="List all configured AI provider profiles and their models/context windows",
    )

    provider_set = provider_sub.add_parser(
        "set", help="Create or update a provider profile and activate it"
    )
    provider_set.add_argument(
        "--provider",
        choices=["openai", "anthropic", "gemini"],
        required=True,
        help="Server wire protocol",
    )
    provider_set.add_argument(
        "--profile-id",
        default=None,
        help="Optional stable profile identifier (allows multiple providers per server type)",
    )
    provider_set.add_argument(
        "--name",
        default=None,
        help="Optional human-readable provider profile name (e.g., 'Local Ollama')",
    )
    provider_set.add_argument("--base-url", default=None, help="Compatible server base URL")
    provider_set.add_argument("--model", default=None, help="Model identifier")
    provider_set.add_argument(
        "--secret",
        default=None,
        help="Vault key name (stored as ${secret:NAME}, empty string for local keyless servers)",
    )
    provider_set.add_argument(
        "--context-window",
        type=int,
        default=None,
        help="Model context window in tokens (prompted interactively if model size is unknown)",
    )
    provider_set.add_argument(
        "--thinking",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable model thinking/reasoning mode",
    )
    provider_set.add_argument(
        "--stream",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable real-time streaming responses",
    )
    provider_set.add_argument(
        "--reasoning-effort",
        choices=["off", "low", "medium", "high"],
        default=None,
        help="Reasoning effort for OpenAI-compatible reasoning models",
    )
    provider_set.add_argument(
        "--thinking-budget",
        type=int,
        default=None,
        help="Thinking token budget for Anthropic/Gemini models",
    )
    provider_set.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Maximum completion output tokens",
    )

    provider_use = provider_sub.add_parser(
        "use", help="Switch the active AI provider profile (and optional model)"
    )
    provider_use.add_argument("profile", help="Provider profile ID or display name")
    provider_use.add_argument("--model", default=None, help="Optional model ID within that profile")

    provider_add_model = provider_sub.add_parser(
        "add-model", help="Add or update a model ID and context window on a provider profile"
    )
    provider_add_model.add_argument("profile", help="Provider profile ID or display name")
    provider_add_model.add_argument("--model", required=True, help="Model identifier")
    provider_add_model.add_argument(
        "--context-window",
        type=int,
        default=None,
        help="Model context window in tokens (>= 1024)",
    )
    provider_add_model.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Optional per-model max output tokens override",
    )
    provider_add_model.add_argument(
        "--activate",
        action="store_true",
        help="Also select this model as active on the provider",
    )

    provider_del_model = provider_sub.add_parser(
        "remove-model", help="Remove a model ID from a provider profile"
    )
    provider_del_model.add_argument("profile", help="Provider profile ID or display name")
    provider_del_model.add_argument("--model", required=True, help="Model identifier to remove")

    provider_delete = provider_sub.add_parser(
        "delete", help="Delete a configured AI provider profile"
    )
    provider_delete.add_argument("profile", help="Provider profile ID or display name")

    # Persistent chat history subcommands
    chats_parser = subparsers.add_parser("chats", help="Manage persistent JSONL chat history sessions")
    chats_sub = chats_parser.add_subparsers(dest="chats_action", required=True)
    chats_list = chats_sub.add_parser("list", help="List saved chat sessions")
    chats_list.add_argument("--limit", type=int, default=20)
    chats_show = chats_sub.add_parser("show", help="Print messages in a saved chat session")
    chats_show.add_argument("session_id", help="Chat session ID")
    chats_del = chats_sub.add_parser("delete", help="Delete a saved chat session")
    chats_del.add_argument("session_id", help="Chat session ID")

    # Versioning & rollback subcommands
    history_parser = subparsers.add_parser("history", help="Show pure-Python Git history of ~/.em-harness")
    history_parser.add_argument("--limit", type=int, default=20, help="Maximum commits to display")

    rollback_parser = subparsers.add_parser("rollback", help="Roll back ~/.em-harness to a commit SHA")
    rollback_parser.add_argument("commit_sha", help="Full or abbreviated Git commit SHA")

    # Tool approval policy subcommands
    approval_parser = subparsers.add_parser(
        "approval", help="Configure tool approval policy (auto_approve, auto_safe, always_review)"
    )
    approval_sub = approval_parser.add_subparsers(dest="approval_action", required=True)
    approval_sub.add_parser("show", help="Show active tool approval policy")
    approval_set = approval_sub.add_parser("set", help="Update tool approval policy")
    approval_set.add_argument(
        "policy",
        choices=["auto_approve", "auto_safe", "always_review"],
        help="Approval policy mode",
    )

    # Mode listing subcommand
    modes_parser = subparsers.add_parser("modes", help="Inspect installed agent modes")
    modes_sub = modes_parser.add_subparsers(dest="modes_action", required=True)
    modes_sub.add_parser("list", help="List built-in and custom modes")

    # Built-in CodeGraph CLI inspection (`em-harness codegraph [index|map|find|impact]`)
    cg_parser = subparsers.add_parser(
        "codegraph", help="Run built-in AST & NetworkX CodeGraph analysis on the workspace"
    )
    cg_sub = cg_parser.add_subparsers(dest="codegraph_action", required=True)
    cg_idx = cg_sub.add_parser("index", help="Index workspace source files into the CodeGraph")
    cg_idx.add_argument("--path", default=".", help="Workspace-relative path to index")
    cg_map = cg_sub.add_parser("map", help="Print PageRank-ranked repository skeleton map")
    cg_map.add_argument("--max-files", type=int, default=20)
    cg_find = cg_sub.add_parser("find", help="Find AST symbols matching a query")
    cg_find.add_argument("query", help="Symbol name or substring")
    cg_imp = cg_sub.add_parser("impact", help="Compute transitive blast radius for a symbol or file")
    cg_imp.add_argument("target", help="Symbol name or workspace-relative file path")

    # Headless / non-interactive execution (`em-harness exec "<prompt>"`) — Codex / OpenCode / Claude Code style
    exec_parser = subparsers.add_parser(
        "exec", help="Run a single non-interactive agent turn from CLI/CI and print the result"
    )
    exec_parser.add_argument("prompt", help="User prompt to execute")
    exec_parser.add_argument("--mode", dest="exec_mode", default="agent", help="Mode to run in (default: agent)")
    exec_parser.add_argument(
        "--approval",
        choices=["auto_approve", "auto_safe", "always_review"],
        default=None,
        help="Override tool approval policy for this headless run",
    )
    exec_parser.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output")
    exec_parser.add_argument(
        "--thermal-pause-temp",
        type=float,
        default=None,
        help="Optional CPU/GPU pause threshold in °C (enables Thermal Guard for this run)",
    )
    exec_parser.add_argument(
        "--thermal-resume-temp",
        type=float,
        default=None,
        help="Optional CPU/GPU cooldown resume temperature in °C (must be < pause threshold)",
    )
    exec_parser.add_argument(
        "--thermal-poll-interval",
        type=float,
        default=None,
        help="Optional Thermal Guard polling interval in seconds while cooling",
    )
    exec_parser.add_argument(
        "--no-thermal-guard",
        action="store_true",
        help="Disable Thermal Guard for this headless run even if enabled in settings",
    )

    # ModularRSI Validation Gate subcommand (`em-harness eval --mode <name>`)
    eval_parser = subparsers.add_parser(
        "eval", help="Run ModularRSI Validation Gate checks for a mode inside the active workspace"
    )
    eval_parser.add_argument("--mode", required=True, help="Target mode name to validate")
    eval_parser.add_argument(
        "--check-cmd",
        default=None,
        help="Optional deterministic verification command to run in the active workspace",
    )

    # Daemonless OCI image management subcommands (zero Docker required)
    image_parser = subparsers.add_parser(
        "image", help="Manage daemonless OCI/Docker workspace images (import/export/pull/build)"
    )
    image_sub = image_parser.add_subparsers(dest="image_action", required=True)
    image_sub.add_parser("list", help="List locally unpacked OCI workspace images")
    img_ubuntu = image_sub.add_parser(
        "ensure-ubuntu", help="Ensure default Ubuntu 24.04 workspace image is ready"
    )
    img_ubuntu.add_argument("--offline", action="store_true", help="Bootstrap embedded Ubuntu 24.04 without network")
    img_pull = image_sub.add_parser("pull", help="Pull an OCI image directly from Registry v2 via httpx")
    img_pull.add_argument("image_ref", help="Image reference (e.g. ubuntu:24.04)")
    img_imp = image_sub.add_parser("import", help="Import a docker save or OCI layout .tar archive")
    img_imp.add_argument("tar_path", help="Path to .tar or .tar.gz archive")
    img_imp.add_argument("--name", default=None, help="Optional image name:tag override")
    img_exp = image_sub.add_parser("export", help="Export an OCI image as a docker-load-compatible .tar")
    img_exp.add_argument("image_ref", help="Source image name:tag in local store")
    img_exp.add_argument("output_tar", help="Destination .tar path")
    img_exp.add_argument("--tag", default=None, help="Optional output RepoTag override")
    img_build = image_sub.add_parser("build", help="Build a custom OCI image from a subset Dockerfile")
    img_build.add_argument("dockerfile", help="Path to Dockerfile")
    img_build.add_argument("--tag", required=True, help="Output image name:tag")
    img_build.add_argument("--context", default=".", help="Build context directory for COPY instructions")
    img_del = image_sub.add_parser("delete", help="Delete a locally stored OCI image")
    img_del.add_argument("image_ref", help="Image name:tag or slug to remove")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    vault = SecretVault()
    try:
        return _run_command(args, vault)
    except KeyboardInterrupt:
        print("Cancelled.", file=sys.stderr)
        return 130
    except EOFError:
        print("ERROR: Interactive input aborted (EOF).", file=sys.stderr)
        return 1
    except (
        ValueError,
        KeyError,
        FileNotFoundError,
        PermissionError,
        PathSecurityError,
        ValidationError,
    ) as exc:
        msg = sanitize_terminal_text(vault.redact(str(exc)))
        print(f"ERROR: {msg}", file=sys.stderr)
        return 1


def _run_command(args: argparse.Namespace, vault: SecretVault) -> int:
    harness_home = get_harness_home(Path(args.harness_home) if args.harness_home else None)
    git_store = DulwichConfigStore(harness_home)

    if args.command == "secret":
        if args.secret_action == "set":
            secret_value = (
                args.value
                if args.value is not None
                else getpass.getpass(f"Enter secret value for {args.key}: ")
            )
            if not secret_value:
                print("Aborted: secret value cannot be empty.", file=sys.stderr)
                return 1
            vault.set_secret(args.key, secret_value)
            print(f"Stored secret '{args.key}' securely. Reference it as ${{secret:{args.key}}}.")
            return 0
        if args.secret_action == "list":
            keys = vault.list_keys()
            if not keys:
                print("No secrets stored yet.")
            else:
                for key in keys:
                    print(f"  - {key}  (${{secret:{key}}})")
            return 0
        if args.secret_action == "delete":
            removed = vault.delete_secret(args.key)
            if removed:
                print(f"Deleted secret '{args.key}'.")
                return 0
            print(f"Secret '{args.key}' was not found.", file=sys.stderr)
            return 1

    if args.command == "provider":
        settings = load_settings(harness_home)
        if args.provider_action == "show":
            print(settings.llm.model_dump_json(indent=2))
            return 0
        if args.provider_action == "list":
            for prof in settings.providers:
                active_tag = " [ACTIVE]" if prof.id == settings.active_provider_id else ""
                print(f"  {sanitize_terminal_text(prof.id)}  ({sanitize_terminal_text(prof.name)})  [{prof.provider}]  {sanitize_terminal_text(prof.base_url)}{active_tag}")
                for entry in prof.models:
                    m_tag = "*" if entry.model_id == prof.active_model else " "
                    ctx = resolve_context_window(
                        entry.model_id,
                        configured_override=entry.context_window_tokens,
                        custom_registry=settings.model_context_windows,
                    )
                    ctx_str = f"{ctx:,} tokens" if ctx is not None else "unknown"
                    print(f"    {m_tag} {sanitize_terminal_text(entry.model_id)}  (context={ctx_str})")
            return 0
        if args.provider_action == "use":
            try:
                prof = settings.set_active_provider(args.profile, model_id=args.model)
            except KeyError as exc:
                print(f"ERROR: {exc}", file=sys.stderr)
                return 1
            save_settings(settings, harness_home=harness_home)
            git_store.commit_all(
                f"config: switch active provider to {prof.id} ({settings.llm.model})"
            )
            print(f"Active provider is now '{prof.name}' ({prof.id}) -> {prof.provider}:{settings.llm.model}")
            return 0
        if args.provider_action == "add-model":
            target_prof = settings.get_provider(args.profile)
            if target_prof is None:
                print(f"ERROR: Provider profile '{args.profile}' not found.", file=sys.stderr)
                return 1
            try:
                entry = target_prof.upsert_model(
                    args.model,
                    context_window_tokens=args.context_window,
                    max_tokens=args.max_tokens,
                    activate=args.activate,
                )
            except Exception as exc:
                print(f"ERROR: {exc}", file=sys.stderr)
                return 1
            if args.context_window is not None:
                settings.model_context_windows[entry.model_id] = int(args.context_window)
            settings.sync_active_llm()
            save_settings(settings, harness_home=harness_home)
            git_store.commit_all(f"config: upsert model {entry.model_id} on {target_prof.id}")
            ctx_label = f"{entry.context_window_tokens:,} tokens" if entry.context_window_tokens else "auto/prompt"
            print(
                f"Saved model '{sanitize_terminal_text(entry.model_id)}' (context={ctx_label}) "
                f"under provider '{sanitize_terminal_text(target_prof.name)}' ({target_prof.id})."
            )
            return 0
        if args.provider_action == "remove-model":
            target_prof = settings.get_provider(args.profile)
            if target_prof is None:
                print(f"ERROR: Provider profile '{args.profile}' not found.", file=sys.stderr)
                return 1
            if not target_prof.remove_model(args.model):
                print(
                    f"ERROR: Could not remove model '{args.model}' (not found or last remaining model).",
                    file=sys.stderr,
                )
                return 1
            settings.sync_active_llm()
            save_settings(settings, harness_home=harness_home)
            git_store.commit_all(f"config: remove model {args.model} from {target_prof.id}")
            print(
                f"Removed model '{sanitize_terminal_text(args.model)}' "
                f"from provider '{sanitize_terminal_text(target_prof.name)}' ({target_prof.id})."
            )
            return 0
        if args.provider_action == "delete":
            target_prof = settings.get_provider(args.profile)
            if target_prof is None:
                print(f"ERROR: Provider profile '{args.profile}' not found.", file=sys.stderr)
                return 1
            if not settings.delete_provider(target_prof.id):
                print("ERROR: Cannot delete the last remaining provider profile.", file=sys.stderr)
                return 1
            save_settings(settings, harness_home=harness_home)
            git_store.commit_all(f"config: delete provider profile {target_prof.id}")
            print(
                f"Deleted provider profile '{sanitize_terminal_text(target_prof.name)}' "
                f"({target_prof.id})."
            )
            return 0
        if args.provider_action == "set":
            provider = args.provider
            secret_ref = ""
            if args.secret is None:
                secret_ref = f"${{secret:{DEFAULT_SECRETS[provider]}}}"
            elif args.secret.strip():
                raw_name = args.secret.strip()
                secret_ref = raw_name if raw_name.startswith("${secret:") else f"${{secret:{raw_name}}}"
            chosen_model = args.model or DEFAULT_MODELS[provider]
            resolved_window = resolve_context_window(
                chosen_model,
                configured_override=args.context_window,
                custom_registry=settings.model_context_windows,
            )
            if resolved_window is None:
                while True:
                    raw_val = input(
                        f"Unknown context window size for model '{chosen_model}'. "
                        "Enter context window in tokens (e.g. 32768, 128000): "
                    ).strip()
                    try:
                        parsed_window = int(raw_val.replace(",", "").replace("_", ""))
                        if parsed_window < 1024:
                            raise ValueError("must be >= 1024")
                        resolved_window = parsed_window
                        break
                    except ValueError:
                        print("Please enter a valid integer >= 1024 tokens.", file=sys.stderr)
                settings.model_context_windows[chosen_model] = resolved_window
            elif args.context_window is not None:
                settings.model_context_windows[chosen_model] = int(args.context_window)

            new_llm = ProviderSettings(
                provider=provider,
                base_url=args.base_url or DEFAULT_ENDPOINTS[provider],
                model=chosen_model,
                api_key_ref=secret_ref,
                max_tokens=args.max_tokens if args.max_tokens is not None else resolved_window,
                context_window_tokens=args.context_window,
                compaction_threshold=settings.llm.compaction_threshold,
                thinking_enabled=(
                    args.thinking if args.thinking is not None else settings.llm.thinking_enabled
                ),
                reasoning_effort=args.reasoning_effort or settings.llm.reasoning_effort,
                thinking_budget_tokens=(
                    args.thinking_budget
                    if args.thinking_budget is not None
                    else settings.llm.thinking_budget_tokens
                ),
                show_thinking=settings.llm.show_thinking,
                stream_enabled=(
                    args.stream if args.stream is not None else settings.llm.stream_enabled
                ),
            )

            target_id = (
                slugify_provider_id(args.profile_id)
                if args.profile_id
                else (
                    slugify_provider_id(args.name)
                    if args.name
                    else f"{provider}-default"
                )
            )
            existing_prof = settings.get_provider(target_id)
            model_ctx = (
                args.context_window
                if args.context_window is not None
                else (resolved_window if resolve_context_window(chosen_model) is None else None)
            )
            if existing_prof is not None:
                existing_prof.name = (args.name or existing_prof.name).strip()
                existing_prof.provider = provider
                existing_prof.base_url = new_llm.base_url
                existing_prof.api_key_ref = new_llm.api_key_ref
                if args.max_tokens is not None:
                    existing_prof.max_tokens = args.max_tokens
                existing_prof.compaction_threshold = new_llm.compaction_threshold
                existing_prof.thinking_enabled = new_llm.thinking_enabled
                existing_prof.reasoning_effort = new_llm.reasoning_effort
                existing_prof.thinking_budget_tokens = new_llm.thinking_budget_tokens
                existing_prof.show_thinking = new_llm.show_thinking
                existing_prof.stream_enabled = new_llm.stream_enabled
                existing_prof.upsert_model(
                    chosen_model,
                    context_window_tokens=model_ctx,
                    activate=True,
                )
                settings.upsert_provider(existing_prof, activate=True)
            else:
                prof_name = (args.name or DEFAULT_PROVIDER_NAMES[provider]).strip()
                profile = ProviderProfile(
                    id=target_id,
                    name=prof_name,
                    provider=provider,
                    base_url=new_llm.base_url,
                    api_key_ref=new_llm.api_key_ref,
                    models=[ModelEntry(model_id=chosen_model, context_window_tokens=model_ctx)],
                    active_model=chosen_model,
                    timeout_seconds=new_llm.timeout_seconds,
                    max_tokens=args.max_tokens,
                    compaction_threshold=new_llm.compaction_threshold,
                    thinking_enabled=new_llm.thinking_enabled,
                    reasoning_effort=new_llm.reasoning_effort,
                    thinking_budget_tokens=new_llm.thinking_budget_tokens,
                    show_thinking=new_llm.show_thinking,
                    stream_enabled=new_llm.stream_enabled,
                )
                settings.upsert_provider(profile, activate=True)

            save_settings(settings, harness_home=harness_home)
            active_prof = settings.get_active_provider()
            git_store.commit_all(
                f"config: update LLM provider '{active_prof.id}' to {provider} ({settings.llm.model})"
            )
            print(
                f"Updated provider '{active_prof.name}' ({active_prof.id}) -> {provider} "
                f"({settings.llm.model}, context={resolved_window} tokens, "
                f"thinking={'on' if settings.llm.thinking_enabled else 'off'}, "
                f"stream={'on' if settings.llm.stream_enabled else 'off'}) -> {settings.llm.base_url}"
            )
            return 0

    if args.command == "chats":
        from em_harness.history.store import ChatHistoryStore

        store = ChatHistoryStore(harness_home)
        if args.chats_action == "list":
            sessions = store.list_sessions(limit=args.limit)
            if not sessions:
                print("No saved chat sessions yet.")
                return 0
            for meta in sessions:
                print(
                    f"  {meta.session_id}  [{meta.mode}]  ({meta.message_count} msgs)  "
                    f"{meta.updated_at}  {sanitize_terminal_text(meta.title)}"
                )
            return 0
        if args.chats_action == "show":
            msgs = store.load_messages(args.session_id)
            for msg in msgs:
                if msg.thinking:
                    print(f"[thinking] {sanitize_terminal_text(msg.thinking)}")
                print(f"{msg.role.upper()}: {sanitize_terminal_text(msg.content)}")
            return 0
        if args.chats_action == "delete":
            removed = store.delete_session(args.session_id)
            if removed:
                print(f"Deleted chat session '{args.session_id}'.")
                return 0
            print(f"Chat session '{args.session_id}' was not found.", file=sys.stderr)
            return 1

    if args.command == "history":
        entries = git_store.history(limit=args.limit)
        if not entries:
            print("No commits recorded yet.")
            return 0
        for commit_rec in entries:
            print(
                f"{commit_rec.short_sha}  {commit_rec.timestamp_iso}  "
                f"{sanitize_terminal_text(commit_rec.message)}"
            )
        return 0

    if args.command == "rollback":
        new_sha = git_store.rollback(args.commit_sha)
        print(f"Rolled back ~/.em-harness to {args.commit_sha} (recorded commit {new_sha[:8]}).")
        return 0

    if args.command == "approval":
        settings = load_settings(harness_home)
        if args.approval_action == "show":
            label = APPROVAL_POLICY_LABELS[settings.approval_policy]
            print(f"{settings.approval_policy} ({label})")
            return 0
        if args.approval_action == "set":
            settings.approval_policy = args.policy
            save_settings(settings, harness_home=harness_home)
            git_store.commit_all(f"config: set approval policy to {args.policy}")
            label = APPROVAL_POLICY_LABELS[settings.approval_policy]
            print(f"Updated tool approval policy to {args.policy} ({label}).")
            return 0

    if args.command == "modes":
        workspace = canonicalize_workspace(args.workspace or Path.cwd())
        manager = ModeManager(harness_home=harness_home, workspace=workspace, vault=vault, git_store=git_store)
        for info in manager.list_modes():
            tag = "built-in, immutable" if info.immutable else "custom"
            print(f"  {sanitize_terminal_text(info.name):<18} [{tag}]  {sanitize_terminal_text(info.description)}")
        return 0

    if args.command == "codegraph":
        import json as _json
        from em_harness.tools.codegraph import CodeGraphToolkit

        workspace = canonicalize_workspace(args.workspace or Path.cwd())
        cg = CodeGraphToolkit(workspace=workspace, vault=vault)
        if args.codegraph_action == "index":
            res = cg.execute("codegraph_index", {"path": args.path})
            print(_json.dumps(res, indent=2, ensure_ascii=False))
            return 0 if not res.get("error") else 1
        if args.codegraph_action == "map":
            res = cg.execute("codegraph_repo_map", {"max_files": args.max_files})
            print(res.get("repo_map", ""))
            return 0
        if args.codegraph_action == "find":
            res = cg.execute("codegraph_find_symbol", {"query": args.query})
            print(_json.dumps(res, indent=2, ensure_ascii=False))
            return 0
        if args.codegraph_action == "impact":
            res = cg.execute("codegraph_impact_analysis", {"target": args.target})
            print(_json.dumps(res, indent=2, ensure_ascii=False))
            return 0 if res.get("found") else 1

    if args.command == "exec":
        import asyncio as _asyncio
        import json as _json
        from em_harness.llm.base import Message, new_message_id
        from em_harness.llm.factory import create_provider
        from em_harness.runtime.thermal import ThermalGuard, ThermalPauseStatus

        workspace = canonicalize_workspace(args.workspace or Path.cwd())
        settings = load_settings(harness_home)
        thermal_updates: dict[str, Any] = {}
        if args.no_thermal_guard:
            thermal_updates["thermal_guard_enabled"] = False
        else:
            if args.thermal_pause_temp is not None:
                thermal_updates["thermal_guard_enabled"] = True
                thermal_updates["thermal_pause_temp_c"] = float(args.thermal_pause_temp)
            if args.thermal_resume_temp is not None:
                thermal_updates["thermal_guard_enabled"] = True
                thermal_updates["thermal_resume_temp_c"] = float(args.thermal_resume_temp)
            if args.thermal_poll_interval is not None:
                thermal_updates["thermal_poll_interval_seconds"] = float(args.thermal_poll_interval)
        if thermal_updates:
            settings = HarnessSettings.model_validate(
                settings.model_copy(update=thermal_updates).model_dump()
            )
        thermal_guard = ThermalGuard(get_settings=lambda: settings)
        manager = ModeManager(harness_home=harness_home, workspace=workspace, vault=vault, git_store=git_store)
        manager.thermal_guard = thermal_guard
        policy = args.approval or settings.approval_policy

        def _on_cli_thermal(status: ThermalPauseStatus) -> None:
            hottest = status.hottest_reading
            if status.paused:
                lbl = hottest.label if hottest is not None else "CPU/GPU"
                tmp = f"{hottest.temp_c:.1f}°C" if hottest is not None else "hot"
                print(
                    f"[thermal] Paused ({lbl} {tmp} >= {status.pause_temp_c:.1f}°C); "
                    f"waiting for <= {status.resume_temp_c:.1f}°C...",
                    file=sys.stderr,
                )
            else:
                tmp = f"{hottest.temp_c:.1f}°C" if hottest is not None else "cooled"
                print(
                    f"[thermal] Resuming ({tmp} <= {status.resume_temp_c:.1f}°C after {status.elapsed_seconds:.1f}s).",
                    file=sys.stderr,
                )

        async def _run_headless() -> Any:
            if args.exec_mode != "base":
                await manager.switch_mode(args.exec_mode, user_approved=True)
            eff_min_delay, eff_max_delay = settings.effective_api_delay_bounds()
            provider = create_provider(
                settings.llm,
                vault=vault,
                api_delay_min_seconds=eff_min_delay,
                api_delay_max_seconds=eff_max_delay,
            )
            manager.conversation.append(Message(role="user", content=args.prompt, id=new_message_id()))
            try:
                return await manager.run_agent_turn(
                    provider=provider,
                    approval_policy=policy,
                    stream=False,
                    thermal_guard=thermal_guard,
                    on_thermal_status=_on_cli_thermal,
                )
            finally:
                await manager.mcp_manager.shutdown_all()

        turn_res = _asyncio.run(_run_headless())
        if args.as_json:
            print(
                _json.dumps(
                    {
                        "mode": manager.active_mode.metadata.name,
                        "final_text": turn_res.final_text,
                        "tool_events": turn_res.tool_events,
                        "usage": turn_res.usage,
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
        else:
            print(sanitize_terminal_text(turn_res.final_text))
        return 0

    if args.command == "eval":
        from em_harness.runtime.eval_gate import EvalGate

        workspace = canonicalize_workspace(args.workspace or Path.cwd())
        gate = EvalGate(harness_home=harness_home, workspace=workspace)
        report = gate.evaluate_mode(args.mode, verification_command=args.check_cmd)
        print(sanitize_terminal_text(report.summary_text()))
        return 0 if report.passed else 1

    if args.command == "image":
        from em_harness.sandbox.oci_store import OCIImageStore

        store = OCIImageStore(harness_home)
        try:
            if args.image_action == "list":
                imgs = store.list_images()
                if not imgs:
                    print("No local OCI workspace images yet. Run 'em-harness image ensure-ubuntu' or 'import'.")
                    return 0
                for img in imgs:
                    print(
                        f"  {sanitize_terminal_text(img.full_ref):<28} [{img.architecture}/{img.os_name}]  "
                        f"workdir={img.workdir}  source={sanitize_terminal_text(img.source)}"
                    )
                return 0
            if args.image_action == "ensure-ubuntu":
                meta = store.ensure_default_ubuntu(allow_network=not bool(args.offline))
                print(f"Ready: {meta.full_ref} ({meta.rootfs_path}) [source={meta.source}]")
                return 0
            if args.image_action == "pull":
                meta = store.pull_registry_image(args.image_ref)
                print(f"Pulled {meta.full_ref} -> {meta.rootfs_path}")
                return 0
            if args.image_action == "import":
                meta = store.import_tar(Path(args.tar_path), image_name=args.name)
                print(f"Imported {meta.full_ref} -> {meta.rootfs_path}")
                return 0
            if args.image_action == "export":
                res = store.export_docker_tar(
                    args.image_ref, Path(args.output_tar), new_tag=args.tag
                )
                print(
                    f"Exported {res.tar_path} ({res.bytes_written:,} bytes, sha256={res.tar_sha256[:16]}...)"
                )
                return 0
            if args.image_action == "build":
                df_text = Path(args.dockerfile).read_text(encoding="utf-8")
                meta = store.build_from_dockerfile(
                    df_text,
                    tag=args.tag,
                    context_dir=Path(args.context).resolve(),
                )
                print(f"Built {meta.full_ref} -> {meta.rootfs_path}")
                return 0
            if args.image_action == "delete":
                if store.delete_image(args.image_ref):
                    print(f"Deleted OCI image '{args.image_ref}'.")
                    return 0
                print(f"OCI image '{args.image_ref}' not found.", file=sys.stderr)
                return 1
        finally:
            store.clear_caches()

    # Default action: launch the Textual TUI (lazy import to keep CLI fast & minimal RAM)
    workspace = canonicalize_workspace(args.workspace or Path.cwd())
    from em_harness.tui.app import EMHarnessApp

    app = EMHarnessApp(
        workspace=workspace,
        harness_home=harness_home,
        initial_session_id=args.session,
        initial_mode=args.mode,
        initial_workspace_image=args.workspace_image,
        initial_workspace_mount_mode=args.workspace_mount_mode,
    )
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
