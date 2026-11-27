# EM Harness

EM Harness is a lightweight, cross-platform, self-evolving, multi-mode Python AI Agent TUI application designed with defense-in-depth security enforced in harness code.

## Key Capabilities

- **Multi-Provider LLM Support**: Native adapters for **OpenAI-compatible**, **Anthropic-compatible**, and **Gemini-compatible** servers (including local Ollama, vLLM, LM Studio, LiteLLM, Anthropic proxies, and Google Gemini API endpoints).
- **Isolated Mode Workspaces**: Each mode under `~/.em-harness/modes/<name>/` contains its own `system_prompt.md`, `mode.json`, `mcpservers.json`, `skills/`, and `tools/`.
- **Immutable Built-in Modes**:
  - `base`: Hardcoded, read-only minimal chat mode with zero tools and zero MCP servers.
  - `customization`: Meta-builder mode that proposes edits to other modes via staged diffs only.
- **Zero-Secret Configuration**: API keys are stored in the OS keychain (`keyring`) with an isolated `0600` fallback vault outside `~/.em-harness/` and referenced via `${secret:KEY_NAME}`.
- **Sandboxed Custom Tools**: Agent-authored Python tools execute strictly inside `pydantic-monty` with memory/time limits and permission-checked host capabilities (`fs:read_workspace`, `fs:write_workspace`, `fs:list_workspace`).
- **Pure-Python Git Versioning**: Automatic commits and instant rollback of `~/.em-harness/` powered by `dulwich` (zero external `git` CLI dependency).
- **Standalone Zero-Setup Executables**: Single-file PyInstaller binaries for Linux, Windows, and macOS with the `monty` worker binary bundled automatically.

## Quick Start

```bash
# Install in editable mode
pip install -e ".[dev]"

# Store provider API keys safely in the secret vault (never in JSON configs)
em-harness secret set OPENAI_API_KEY
em-harness secret set ANTHROPIC_API_KEY
em-harness secret set GEMINI_API_KEY

# Configure an OpenAI, Anthropic, or Gemini compatible server
em-harness provider set --provider openai --base-url https://api.openai.com/v1 --model gpt-4o --secret OPENAI_API_KEY
em-harness provider set --provider anthropic --base-url https://api.anthropic.com/v1 --model claude-sonnet-4-20250514 --secret ANTHROPIC_API_KEY
em-harness provider set --provider gemini --base-url https://generativelanguage.googleapis.com/v1beta --model gemini-2.5-pro --secret GEMINI_API_KEY

# Launch the TUI against the current directory or an explicit workspace
em-harness --workspace /path/to/project
```

## CLI Commands

| Command | Description |
| --- | --- |
| `em-harness --version` | Print version string and exit |
| `em-harness --workspace <path>` | Launch TUI with canonicalized `${workspace}` |
| `em-harness secret set <KEY>` | Prompt securely and store secret in keychain/vault |
| `em-harness secret list` | List stored secret key names (never values) |
| `em-harness secret delete <KEY>` | Remove a secret from the vault |
| `em-harness provider show` | Display configured provider endpoint & secret reference |
| `em-harness provider set ...` | Configure OpenAI, Anthropic, or Gemini server (prompts for context window if model is unknown) |
| `em-harness history` | Show `dulwich` Git commit history of `~/.em-harness/` |
| `em-harness rollback <sha>` | Roll back `~/.em-harness/` to a prior commit |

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

## Releasing via GitHub Actions

Trigger **.github/workflows/release.yml** via `workflow_dispatch` with:
- `version`: Semantic tag matching `^v[0-9]+\.[0-9]+\.[0-9]+([.-][0-9A-Za-z.-]+)?$` (e.g. `v0.1.0`)
- `prerelease`: `false` or `true`

The pipeline builds single-file executables for Linux (`x86_64`), Windows (`x86_64`), and macOS (`arm64`), bundles `monty` / `monty.exe`, runs `--version` smoke tests, generates `SHA256SUMS.txt`, and publishes a GitHub Release.
