# EM Harness

EM Harness is a lightweight, cross-platform, self-evolving, multi-mode Python AI Agent TUI application designed with defense-in-depth security enforced in harness code.

## Key Capabilities

- **Multi-Provider LLM Support**: Native adapters for **OpenAI-compatible**, **Anthropic-compatible**, and **Gemini-compatible** servers (including local Ollama, vLLM, LM Studio, LiteLLM, Anthropic proxies, and Google Gemini API endpoints).
- **Full TUI Configuration Parity**: Everything configurable via CLI commands (LLM provider/base URL/model/thinking, vaulted secrets, workspace path, context window, sandbox limits, mode switching, chat sessions, and Dulwich Git rollbacks) is directly configurable inside the TUI via modal dialogs (`F2`-`F6`, `Ctrl+T`, `Ctrl+G`, `Ctrl+U`) and slash commands.
- **Model Thinking & Reasoning Support**: Native thinking/reasoning support across OpenAI-compatible (`reasoning_effort`, `reasoning_content`, `<think>` tags), Anthropic-compatible (`thinking` blocks), and Gemini-compatible (`thinkingConfig` / `thought` parts) with toggleable TUI display (`Ctrl+T` / `/thinking`).
- **Persistent Lightweight Chat History**: Disk-backed JSONL chat sessions (`~/.em-harness/sessions/`) with O(1) append and zero-RAM lazy session listing (`F5` / `/chats`), strictly isolated from `customization` mode.
- **Extreme Lightweight Memory Hygiene**: Lazy-loaded modes and modals, bounded TUI scrollback, automatic idle MCP & sandbox unloading on mode switch, old thinking-buffer pruning, and explicit `/unload` (`Ctrl+U`) GC cleanup.
- **Isolated Mode Workspaces**: Each mode under `~/.em-harness/modes/<name>/` contains its own `system_prompt.md`, `mode.json`, `mcpservers.json`, `skills/`, and `tools/`.
- **Immutable Built-in Modes**:
  - `base`: Hardcoded, read-only minimal chat mode with zero tools and zero MCP servers.
  - `customization`: Meta-builder mode equipped with multi-step staging tools (`list_modes`, `read_mode_file`, `stage_mode_file`, `stage_delete_mode_file`, `list_staged_changes`, `open_diff_review`) to build new modes, custom Python tools, skills, prompts, and MCP configs via staged diffs only.
- **Zero-Secret Configuration**: API keys are stored in the OS keychain (`keyring`) with an isolated `0600` fallback vault outside `~/.em-harness/` and referenced via `${secret:KEY_NAME}`.
- **Sandboxed Custom Tools**: Agent-authored Python tools execute strictly inside `pydantic-monty` with memory/time limits and permission-checked host capabilities (`fs:read_workspace`, `fs:write_workspace`, `fs:list_workspace`).
- **Pure-Python Git Versioning**: Automatic commits and instant rollback of `~/.em-harness/` powered by `dulwich` (zero external `git` CLI dependency).
- **Standalone Zero-Setup Executables**: Single-file PyInstaller binaries for Linux, Windows, and macOS with the `monty` worker binary bundled automatically.

## Quick Start

```bash
# Install in editable mode
pip install -e ".[dev]"

# Launch directly into the TUI (configure providers, secrets, thinking, and modes visually via F2-F6)
em-harness --workspace /path/to/project

# Or configure via CLI commands:
em-harness secret set OPENAI_API_KEY
em-harness provider set --provider openai --base-url https://api.openai.com/v1 --model gpt-4o --secret OPENAI_API_KEY --thinking --reasoning-effort medium
```

## CLI Commands (All Also Available Inside the TUI)

| Command | TUI Equivalent | Description |
| --- | --- | --- |
| `em-harness --version` | Status bar | Print version string and exit |
| `em-harness --workspace <path>` | `F2` / `/settings` | Launch TUI with canonicalized `${workspace}` |
| `em-harness --session <id>` | `F5` / `/chats` | Resume a saved JSONL chat session |
| `em-harness secret set/list/delete` | `F3` / `/secrets` | Manage vaulted secrets without exposing raw keys |
| `em-harness provider show/set` | `F2` / `/settings` | Configure OpenAI, Anthropic, or Gemini server & thinking |
| `em-harness chats list/show/delete` | `F5` / `/chats` | Browse, inspect, or delete saved chat sessions |
| `em-harness history` / `rollback` | `Ctrl+G` / `/history` | View `dulwich` Git commits and roll back `~/.em-harness/` |
| `em-harness modes list` | `F4` / `/modes` | Inspect and switch built-in and custom modes |

## Context Compaction & Unknown Model Windows

- EM Harness tracks conversation token usage against the active model's context window and automatically compacts older turns into a sanitized, secret-redacted summary at 80% capacity (or manually via `/compact`).
- If the configured model is not in the built-in OpenAI/Anthropic/Gemini registry (for example, a custom local Ollama/vLLM checkpoint), EM Harness **never silently guesses** — it prompts the user via a TUI modal or CLI prompt for the exact context window size in tokens and persists it under `model_context_windows` in `~/.em-harness/settings.json`.
- Entering `customization` mode still performs a **Hard Context Wipe**, clearing both raw messages and any compacted summaries.

## Security Architecture

1. **Hard Context Isolation**: Switching into `customization` mode immediately clears the active conversation history so untrusted data from another mode cannot prompt-inject self-modifications.
2. **Mode & Core Immutability**: `customization` mode is blocked in harness code from reading or modifying `base`, `customization`, harness source code, binaries, secrets vault, or security policy.
3. **Staged Diffs & Protected HITL Modals**: Proposed changes stay in an in-memory staging buffer and require explicit human approval in a high-contrast TUI modal displaying colorized unified diffs, MCP command/URL warnings, and tool host capability requests.
4. **Canonicalized `${workspace}` & Safe Subprocesses**: Workspace variables are canonicalized via `Path.resolve()`, rejecting `..` escapes and symlink breakouts. Local MCP processes spawn exclusively via `shell=False` argument arrays.
5. **ANSI & OSC Sanitization**: All untrusted LLM, tool, and MCP strings are stripped of ANSI CSI, OSC (including OSC 8 / OSC 52), DCS, and control sequences before TUI rendering.

## Running Tests

```bash
pytest -v
```

## Building Standalone Binaries Locally

```bash
python scripts/build_binary.py
./dist/em-harness --version
```

## Patch Queue (`patches/`)

Drop unified diff `.patch` files into `patches/` (for example `patches/0001-my-fix.patch`, `patches/0002-my-feature.patch`). During GitHub Actions releases, `release.yml` automatically runs `python scripts/apply_patches.py --patches-dir patches` in sorted order before installing, running `pytest -v`, building standalone executables, and publishing the release.

## Releasing via GitHub Actions

Trigger **.github/workflows/release.yml** via `workflow_dispatch` with:
- `version`: Semantic tag matching `^v[0-9]+\.[0-9]+\.[0-9]+([.-][0-9A-Za-z.-]+)?$` (e.g. `v0.1.0`)
- `prerelease`: `false` or `true`

The pipeline applies all `patches/*.patch` files in sorted order, runs the full test suite, builds single-file executables for Linux (`x86_64`), Windows (`x86_64`), and macOS (`arm64`), bundles `monty` / `monty.exe`, runs `--version` smoke tests, generates `SHA256SUMS.txt`, and publishes a GitHub Release.
