"""Command-line entrypoint for EM Harness."""

from __future__ import annotations

import argparse
import getpass
import sys
from pathlib import Path

from em_harness import __version__
from em_harness.config import (
    DEFAULT_ENDPOINTS,
    DEFAULT_MODELS,
    DEFAULT_SECRETS,
    ProviderSettings,
    get_harness_home,
    load_settings,
    save_settings,
)
from em_harness.llm.context import resolve_context_window
from em_harness.modes.manager import ModeManager
from em_harness.security.paths import canonicalize_workspace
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

    provider_set = provider_sub.add_parser("set", help="Update provider configuration")
    provider_set.add_argument(
        "--provider",
        choices=["openai", "anthropic", "gemini"],
        required=True,
        help="Server wire protocol",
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

    # Versioning & rollback subcommands
    history_parser = subparsers.add_parser("history", help="Show pure-Python Git history of ~/.em-harness")
    history_parser.add_argument("--limit", type=int, default=20, help="Maximum commits to display")

    rollback_parser = subparsers.add_parser("rollback", help="Roll back ~/.em-harness to a commit SHA")
    rollback_parser.add_argument("commit_sha", help="Full or abbreviated Git commit SHA")

    # Mode listing subcommand
    modes_parser = subparsers.add_parser("modes", help="Inspect installed agent modes")
    modes_sub = modes_parser.add_subparsers(dest="modes_action", required=True)
    modes_sub.add_parser("list", help="List built-in and custom modes")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    harness_home = get_harness_home(Path(args.harness_home) if args.harness_home else None)
    git_store = DulwichConfigStore(harness_home)
    vault = SecretVault()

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

            settings.llm = ProviderSettings(
                provider=provider,
                base_url=args.base_url or DEFAULT_ENDPOINTS[provider],
                model=chosen_model,
                api_key_ref=secret_ref,
                context_window_tokens=args.context_window,
            )
            save_settings(settings, harness_home=harness_home)
            git_store.commit_all(f"config: update LLM provider to {provider} ({settings.llm.model})")
            print(
                f"Updated provider to {provider} ({settings.llm.model}, context={resolved_window} tokens) "
                f"-> {settings.llm.base_url}"
            )
            return 0

    if args.command == "history":
        entries = git_store.history(limit=args.limit)
        if not entries:
            print("No commits recorded yet.")
            return 0
        for entry in entries:
            print(f"{entry.short_sha}  {entry.timestamp_iso}  {entry.message}")
        return 0

    if args.command == "rollback":
        new_sha = git_store.rollback(args.commit_sha)
        print(f"Rolled back ~/.em-harness to {args.commit_sha} (recorded commit {new_sha[:8]}).")
        return 0

    if args.command == "modes":
        workspace = canonicalize_workspace(args.workspace or Path.cwd())
        manager = ModeManager(harness_home=harness_home, workspace=workspace, vault=vault, git_store=git_store)
        for info in manager.list_modes():
            tag = "built-in, immutable" if info.immutable else "custom"
            print(f"  {info.name:<18} [{tag}]  {info.description}")
        return 0

    # Default action: launch the Textual TUI
    workspace = canonicalize_workspace(args.workspace or Path.cwd())
    from em_harness.tui.app import EMHarnessApp

    app = EMHarnessApp(workspace=workspace, harness_home=harness_home)
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
