# EM Harness

EM Harness is a lightweight, cross-platform, self-evolving, multi-mode Python AI Agent TUI application designed with defense-in-depth security enforced in harness code.

## Key Capabilities

- **Multi-Provider LLM Support**: Native adapters for **OpenAI-compatible**, **Anthropic-compatible**, and **Gemini-compatible** servers (including local Ollama, vLLM, LM Studio, LiteLLM, Anthropic proxies, and Google Gemini API endpoints).
- **Full TUI Configuration Parity**: Everything configurable via CLI commands (LLM provider/base URL/model/thinking, vaulted secrets, workspace path, context window, sandbox limits, mode switching, chat sessions, and Dulwich Git rollbacks) is directly configurable inside the TUI via modal dialogs (`F2`-`F6`, `Ctrl+T`, `Ctrl+G`, `Ctrl+U`) and slash commands.
- **Selectable Real-Time Streaming Mode & Stop Control**: Native SSE streaming across OpenAI-compatible, Anthropic-compatible, and Gemini-compatible servers (`F7` / `/stream`), running in a non-blocking background task with an instant **Stop** button (`Esc` / `/stop`) and smooth scroll-anywhere chat viewport while generating.
- **Built-In `agent` Mode (Zero MCP Servers)**: Includes all 16 `modelcontextprotocol/servers/src/filesystem` tools (`read_text_file`, `read_file`, `read_media_file`, `read_multiple_files`, `write_file`, `append_file`, `edit_file`, `create_directory`, `list_directory`, `list_directory_with_sizes`, `directory_tree`, `move_file`, `copy_file`, `search_files`, `get_file_info`, `list_allowed_directories`), a cancellable workspace `shell` tool for running tests/linters/bug checks, and a `fetch` tool backed by **MarkItDown**.
- **Multi-Provider & Multi-Model Profiles**: Configure multiple named AI providers for each supported server protocol (`openai`, `anthropic`, `gemini`) in `F2 Settings` (or `em-harness provider list/set/add-model/use`), each with multiple model IDs and per-model context window sizes (`/provider use`, `/model`).
- **Live Tool-Call Activity Animations**: Animated spinner indicators in both the status banner and chat timeline show real-time progress while models generate tool call arguments or run tools, eliminating silent/stuck pauses.
- **Human-Readable Tool Approval Inspection**: The protected `ToolApprovalModal` renders shell commands, file writes, unified diffs for `edit_file`, and structured tool arguments in readable Markdown with syntax highlighting (plus a one-click `Show Raw JSON` toggle).
- **Multi-Line Composer & Universal Clipboard Copy/Paste**: Every single-line `ClipboardInput` and multi-line `ClipboardTextArea` / `PromptTextArea` across the entire TUI (composer, Settings, Secrets, Modes, Context Window) supports OS + terminal clipboard `Ctrl+C`, `Ctrl+X`, `Ctrl+V`, `Shift+Insert`, and bracketed paste.
- **Live MCP Tool Discovery & Execution**: Configured stdio and HTTP MCP servers automatically perform `initialize` + `tools/list` on startup, expose all discovered tools to the active LLM, execute `tools/call` with secret redaction, and display loaded MCP server tool lists in the chat timeline and Modes manager.
- **Flexible Skill Import (URL, Directory, or Inline Markdown)**: Add skills to any mode directly from an `http(s)://` URL (including GitHub tree/blob links), a local skill directory path (`SKILL.md` + reference docs), a local file, or inline Markdown.
- **Top Bar Context Window Usage**: Both the top status bar (`CTX:`) and the dedicated model header bar (`Context Window Used: used/total (%)`) show live whole-chat context window consumption.
- **Context-Length Default Max Output Tokens**: Max output tokens automatically defaults to the active model's resolved context window length (with optional manual override in `F2 Settings` or CLI `--max-tokens`).
- **Unconditional Manual Compaction**: The `Compact` button and `/compact` command compact any non-empty conversation immediately without requiring a minimum message count.
- **Per-Message Token & Speed Telemetry**: Every user and assistant message displays a compact metrics footer underneath showing generation speed (`tk/s`), current context window usage, and total token counts (using provider-reported usage with automatic local estimation fallback).
- **Dynamic Send/Stop & Inline Compact Controls**: The composer button automatically switches between muted `Send` (empty input), active `Send` (typed input), and `Stop` (while generating), paired with a one-click `Compact` button right beside it.
- **Live Mid-Session Tool Approval Policy**: Switch anytime—even mid-turn or while a `ToolApprovalModal` is open—via `F8 Approval`, `/approval`, or `F2 Settings` between **Auto Approval**, **Auto Safe Approval**, and **Always Review** and have the change take immediate effect.
- **Readable Markdown TUI Message Boxes**: Distinct, bordered Markdown-rendered boxes for **User Text**, **Assistant Thinking**, and **Assistant Response** with live streaming updates and OSC-8 hyperlink isolation.
- **Model Thinking & Reasoning Support**: Native thinking/reasoning support across OpenAI-compatible (`reasoning_effort`, `reasoning_content`, `<think>` tags), Anthropic-compatible (`thinking` blocks), and Gemini-compatible (`thinkingConfig` / `thought` parts) with toggleable TUI display (`Ctrl+T` / `/thinking`).
- **Persistent Lightweight Chat History**: Disk-backed JSONL chat sessions (`~/.em-harness/sessions/`) with O(1) append and zero-RAM lazy session listing (`F5` / `/chats`), strictly isolated from `customization` mode.
- **Extreme Lightweight Memory Hygiene**: Lazy-loaded modes and modals, bounded TUI scrollback, automatic idle MCP & sandbox unloading on mode switch, old thinking-buffer pruning, and explicit `/unload` (`Ctrl+U`) GC cleanup.
- **Isolated Mode Workspaces**: Each mode under `~/.em-harness/modes/<name>/` contains its own `system_prompt.md`, `mode.json`, `mcpservers.json`, `skills/`, and `tools/`.
- **Immutable Built-in Modes**:
  - `base`: Hardcoded, read-only minimal chat mode with zero tools and zero MCP servers.
  - `agent`: Built-in autonomous coding & debugging mode with built-in filesystem tools, workspace `shell` execution, and MarkItDown `fetch` (zero MCP servers).
  - `customization`: Meta-builder mode equipped with multi-step staging tools (`list_modes`, `read_mode_file`, `stage_mode_file`, `stage_delete_mode_file`, `list_staged_changes`, `open_diff_review`) to build new modes, custom Python tools, skills, prompts, and MCP configs via staged diffs only.
- **Zero-Secret Configuration**: API keys are stored in the OS keychain (`keyring`) with an isolated `0600` fallback vault outside `~/.em-harness/` and referenced via `${secret:KEY_NAME}`.
- **Sandboxed Custom Tools**: Agent-authored Python tools execute strictly inside `pydantic-monty` with memory/time limits and permission-checked host capabilities (`fs:read_workspace`, `fs:write_workspace`, `fs:list_workspace`).
- **Pure-Python Git Versioning**: Automatic commits and instant rollback of `~/.em-harness/` powered by `dulwich` (zero external `git` CLI dependency).
- **Standalone Zero-Setup Executables**: Single-file PyInstaller binaries for Linux, Windows, and macOS with the `monty` worker binary bundled automatically.

## Quick Start

```bash
# Install in editable mode
pip install -e ".[dev]"

# Launch directly into the TUI (configure providers, secrets, thinking, and modes visually via F2-F8)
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
| `em-harness provider show/set` | `F2` / `/settings` / `F7` | Configure OpenAI, Anthropic, or Gemini server, streaming & thinking |
| `em-harness chats list/show/delete` | `F5` / `/chats` | Browse, inspect, or delete saved chat sessions |
| `em-harness history` / `rollback` | `Ctrl+G` / `/history` | View `dulwich` Git commits and roll back `~/.em-harness/` |
| `em-harness approval show/set` | `F8` / `/approval` | Select Auto Approval, Auto Safe Approval, or Always Review |
| `em-harness modes list` | `F4` / `/modes` | Inspect and switch built-in (`base`, `agent`, `customization`) and custom modes |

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
- `version`: Semantic tag matching `^v[0-9]+\.[0-9]+\.[0-9]+([.-][0-9A-Za-z.-]+)?$` (e.g. `v0.3.1`)
- `prerelease`: `false` or `true`

The pipeline applies all `patches/*.patch` files in sorted order, runs the full test suite, builds single-file executables for Linux (`x86_64`), Windows (`x86_64`), and macOS (`arm64`), bundles `monty` / `monty.exe`, runs `--version` smoke tests, generates `SHA256SUMS.txt`, and publishes a GitHub Release.

### MCP configuration and troubleshooting

In **F4 Modes**, select a mode and edit its `mcpServers` JSON, then choose
**Save MCP JSON**. Saving replaces that mode's server list; switches control
which entries are enabled. Starting a server executes the configured command
with your user's permissions, so only configure servers you trust. For example:

```json
{
  "mcpServers": {
    "memory": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-memory"]
    }
  }
}
```

Node.js and npx must be installed on the host. The first npx launch may need
network access. Loaded servers and tool names (or startup errors) appear in
Modes and in the chat. The customization mode retains its isolated meta-tool
policy and does not expose MCP tools to its model. The standalone Linux binary
restores the host library search path when starting MCP subprocesses; if Node
still reports a missing `libffi.so`, install the compatible libffi package for
that Node installation using your operating system's package manager.
Clipboard access depends on terminal support for bracketed paste or a local
clipboard utility (such as `wl-paste`/`wl-copy` or `xclip`); terminals may
intercept shortcuts before the app receives them. Token counts marked `~` are
estimates, not exact billing figures.

### v0.3.1 Highlights — Zero-Install Daemonless OCI Workspaces, Ephemeral Sub-Agents, Modular & Regularized RSI & Automatic Memory Unloading

- **100% Standalone Daemonless OCI / Docker Image Workspaces (Zero Docker, Zero Python, Zero Git Required)**:
  - Pure-Python `OCIImageStore` & `OCIArchiveReader` (`sandbox/oci_store.py`) streams `docker save` (`manifest.json`), OCI Image Layout (`index.json`), and plain rootfs `.tar`/`.tar.gz` archives in bounded 1 MiB chunks with whiteout (`.wh.*`, `.wh..wh..opq`) handling and strict path-traversal/symlink-escape rejection.
  - Default Ubuntu 24.04 workspace (`ubuntu:24.04`) pulls directly via bundled `httpx` from OCI Registry v2 / Ubuntu Cloud Images (or bootstraps an embedded offline Ubuntu 24.04 rootfs with non-root UID 1000 `agent` + `/workspace`).
  - Pure-Python subset `Dockerfile` builder (`FROM`, `ENV`, `WORKDIR`, `COPY`, `RUN`, `USER`) and CoW upperdir layer snapshot exporter producing standard `docker load -i out.tar`-compatible archives + `SHA256SUMS`.
  - Cross-platform `RootfsRunner` (`sandbox/rootfs_runner.py`): native Linux unprivileged `ctypes` `unshare(CLONE_NEWUSER|CLONE_NEWNS)` + `chroot`, bundled static `proot` fallback, macOS/Windows SHA-256-verified self-contained microVM runtime resolution, and portable rootfs fallback — plus `--workspace-image`, `/workspace-image`, and `em-harness image` CLI commands.
- **Ephemeral Sub-Agent Delegation (Zero Extra Dependencies)**:
  - New immutable read-only built-in `explorer` mode (`SAFE_FILESYSTEM_TOOLS` only, auto-approved under `auto_safe`).
  - `SubagentRunner` (`runtime/subagent.py`) & `spawn_subagent` tool with blank child conversation context (zero parent history leak), configurable `max_nesting_depth` / `max_subagent_rounds` / `max_subagent_tokens`, pure-`dulwich` isolated temp-tree workspace diffs (zero host `git` binary), line-streamed `sessions/<id>.subagents.jsonl` traces, and guaranteed `try ... finally` immediate memory teardown.
- **Modular & Regularized Recursive Self-Improvement (ModularRSI + RRSI)**:
  - 5-module `ModeMetadata` Pydantic sub-configs (`loop_policy`, `observation_policy`, `context_policy`, `completion_gate`).
  - Line-streaming Contrastive Trajectory Analysis (CTA) distiller (`history/trajectory.py`) over `sessions/*.jsonl` capped at <= 32 KiB with secret redaction & anonymization.
  - RRSI guards in `StagingBuffer`: temporally annealed per-cycle edit budgets, pre-review overfitting critic pass, and dead-skill/tool structural pruner.
  - `EvalGate` (`runtime/eval_gate.py`) + `em-harness eval --mode <name>` CLI + automatic `DulwichConfigStore.rollback()` on validation regression.
- **Always-On Automatic Unused Memory Release**:
  - Upgraded `MemoryManager` automatically unloads idle OCI rootfs/microVM runtimes, OCI metadata caches, Monty sandbox runners, inactive toolkits, CTA distillers, EvalGate objects, stale staging buffers, and older in-memory thinking turns after every turn, mode switch, sub-agent run, idle timeout, and `Ctrl+U`, plus OS heap arena trimming (`malloc_trim(0)` / `EmptyWorkingSet`).

### v0.2.2 Highlights — Attachment & Chat History Fixes, Easy Workspace Picker, Portable Document Tools & No Shell Timeouts
- **File Attachment Discovery Fix**: Exported `SUPPORTED_ATTACHMENT_EXTENSIONS` (and compound-suffix helper `is_supported_attachment_path`) from `em_harness.attachments` so the **Attach File** modal (`Ctrl+O`) opens and lists workspace files cleanly without `ImportError`.
- **Saved Chat History Reload Fix**: Fixed `_rebuild_chat_timeline` to read `msg.tool_name` instead of `msg.name` when restoring saved chat sessions containing tool calls, eliminating `AttributeError` when opening previous chats.
- **Interactive Workspace Directory Picker**: Added a dedicated `WorkspacePickerModal` (accessible via the top-bar **Workspace** button, `/workspace [path]`, and **Browse...** in **F2 Settings**) plus a quick-select dropdown of discovered directories (current, parent, CWD, Home, sibling & subdirectory folders) with live path filtering.
- **Built-in Document Tools for Any Agent**: Built-in Word, PowerPoint, Excel, PDF, and local OCR tools can now be enabled/disabled on `agent`, `base`, or any custom mode (individually or via one-click **+ Enable All Doc Tools** / **Disable All Doc Tools** in **F4 Modes**) and enabled directly when creating a new custom agent.
- **Unbounded Shell Execution (No Timeouts)**: Removed shell command timeouts across `run_shell_tool`, `SHELL_TOOL_DEFINITION`, and **F2 Settings** so long-running builds, tests, and scripts never abort prematurely while remaining instantly cancellable via **Stop** (`Esc`).

### v0.2.1 Highlights — UX, Context Engineering & Document Agent Upgrade

- **Modernized OpenCode / KiloCode-inspired TUI & Composer**: Cleaner dark visual hierarchy, message-level top toolbars (**Select Text**, **Edit / Edit Selection**, **Copy Message**, **Delete**), docked composer metadata strip with active mode/model/shortcuts, **Attach File** (`Ctrl+O`), live attachment chips with individual removal, and preserved clipboard workflows.
- **Message-Level Context Editing**:
  - **Delete** any message from the top toolbar (with confirmation showing linked tool-call/result dependencies) or via `/delete <index>`. Deletion persists to JSONL and genuinely removes the content from all subsequent provider requests while preserving tool-call/tool-result invariants.
  - **Edit or Edit Selection**: Select text inside **Select Text** view and click **Edit Selection** (or click **Edit** for full-message edits, or `/edit <index> <text>`). Unselected text is preserved verbatim, edited turns display an `edited` badge, stale downstream turns are consistently truncated, and changes persist across restarts.
- **Full-Conversation Context Compaction (Zero Recent-Message Retention)**:
  - Manual (**Compact** / `/compact`) and automatic compaction now summarize the **entire** conversation into a single structured Markdown summary message (`messages_preserved == 0`, zero raw recent messages retained), normalizing tool-call integrity before compaction.
  - Atomic failure protection preserves the original conversation untouched if summary generation fails, and the compaction card reports original tokens, resulting tokens, tokens saved, and compression ratio.
- **Prompt Caching Optimization & Real Telemetry**:
  - Deterministic static system prompt normalization, sorted canonical tool definitions/schemas, and canonical JSON tool-argument serialization keep static prompt prefixes byte-stable across turns.
  - Provider-aware prompt caching: Anthropic `cache_control: {"type": "ephemeral"}` breakpoints (with automatic fallback stripping for strict compatible endpoints), OpenAI/DeepSeek prefix ordering and cached-token usage parsing, and Gemini `cachedContentTokenCount` parsing.
  - Real cache read/write/hit-ratio telemetry is surfaced in the chat header and message footers **only when returned by the provider** — never fabricated.
- **First-Class File Attachments & Multimodal Input**:
  - Attach multiple workspace files (`Ctrl+O`, **Attach File**, or `/attach <path>`) across images (`PNG`, `JPEG`, `WEBP`), `PDF`, `DOCX`, `PPTX`, `XLSX`, `TXT`, `MD`, `CSV`, `JSON`, and code files with size limits, path-traversal protection, and bounded text extraction.
  - Native multimodal serialization for OpenAI (`image_url`), Anthropic (`image` and `document` PDF blocks), and Gemini (`inlineData`), with automatic text extraction fallbacks and lightweight JSONL history persistence (no base64 bloat on disk).
- **New Immutable Built-in `documents` Mode (Zero MCP Required)**:
  - Built-in **Documents & Presentations Agent** (`em-harness --mode documents` or `/mode documents`) protected as an immutable mode in `SecurityPolicy` and strictly isolated from `customization`.
  - Built-in tools cover universal inspection (`inspect_document`, `extract_document_text`, `extract_document_metadata`, `extract_tables`, `list_document_pages`), Word (`create_docx`, `read_docx`, `edit_docx`, `add_docx_content`), PowerPoint (`create_presentation`, `read_presentation`, `inspect_slide`, `edit_slide`, `add_slide`, `delete_slide`, `add_slide_image`, `add_slide_chart` with curated high-contrast themes and layout quality checks), Excel (`create_workbook`, `read_workbook`, `edit_workbook`, `inspect_worksheet`), PDF (`read_pdf`, `extract_pdf_text`, `extract_pdf_tables`, `render_pdf_pages`), and **local offline OCR** (`ocr_image`, `ocr_pdf`, `extract_scanned_document_text`).
  - **Local Offline OCR Engine**: Powered by `rapidocr-onnxruntime` (100% local ONNX inference, cross-platform with zero external system binary requirement and zero cloud uploads) with optional local `tesseract` CLI fallback for additional language packs.
  - All document read/inspection/OCR tools are classified as safe read-only; document creation and editing tools require write approval under `auto_safe`/`always_review` and prevent silent overwrites unless `overwrite=True`.

### v0.1.11 Highlights

- **Descriptive, readable message action buttons**: Fixed Textual tall button border clipping that rendered blank dark boxes on message cards by introducing `CompactActionButton` (`compact=True` + borderless single-row styling) with clear labels (**Select Text** / **Hide Text**, **Copy Message**, **Copy Notice**, **Copy Activity**) and hover tooltips.
- **Live API model discovery & metadata**: Added **Fetch Models from API** and **+ Add All Fetched** inside **F2 Settings** to query `/models` on OpenAI-compatible (including OpenRouter, vLLM, LM Studio, Ollama, and llama.cpp `/props` context fallback), Anthropic-compatible, and Gemini-compatible APIs, displaying each model's context window, max output tokens, owner, and description and auto-filling them on selection.
- **Automatic ChatGPT-style chat naming**: New regular chats automatically receive a clean title on the first message and asynchronously upgrade to a concise LLM-generated title (displayed in the chat header and **F5 Chats**), with `/rename <title>` support while keeping customization mode strictly isolated.
- **Full API error reporting**: Replaced bare `[error]` notices with structured error extraction (`extract_api_error_detail`, `format_api_error`, `ProviderAPIError`) that displays HTTP status codes, JSON API error messages/types, mid-stream SSE errors, and descriptive timeout/connection reasons instead of empty strings while preserving secret redaction.

### v0.1.10 Highlights

- **Sandbox compatibility & hardening**: Updated `MontySandboxRunner` and `resolve_monty_binary()` to support `pydantic-monty` 1.x worker pools and runtime wheel layouts, added 10 MiB host I/O bounds, and enforced symlink confinement on workspace listings.
- **Defense-in-depth security fixes**: Disabled Rich markup in HITL diff/approval modals to prevent diff spoofing, scrubbed ambient host secrets from shell and MCP subprocesses, tightened `auto_safe` shell/URL checks (blocking path escapes, secret directories, mutating flags, and private/metadata hosts), blocked cloud metadata endpoints in `fetch`/`markitdown`, normalized staged paths before security auditing, and enforced atomic `0600` vault file writes.
- **Provider, compaction, and persistence reliability**: Preserved tool-call/result pairing during compaction, normalized post-compaction role ordering for Anthropic and Gemini, prevented duplicate OpenAI reasoning capture and unclosed `<think>` leaks, added safe staged `dulwich` rollbacks with in-memory reload, and added automatic JSONL session index recovery.
- **TUI & CLI polish**: Added `Escape` dismissal across all modals, two-click confirmation for destructive delete/rollback actions, password-field clipboard protection, composer input preservation when busy, MCP cleanup on exit, and sanitized CLI error reporting without raw tracebacks.

### v0.1.9 Highlights

- **MCP JSON-only editor & per-tool toggles**: Edit MCP servers directly in the `mcpServers` JSON panel under **F4 Modes**. Once loaded, every discovered MCP tool is listed under its server with an individual ON/OFF switch.
- **Copy from every message box**: User, Thinking, Assistant, System Notice, Tool Activity, and Compaction boxes all provide one-click **Copy**, a **Select** raw-text view (for partial selection), and `Ctrl+C` / `y` keyboard copy.
- **Agent Skills (`SKILL.md`) best practices**: Full YAML frontmatter parsing/validation (`name`, trigger-oriented `description`, `license`, `compatibility`, `metadata`, `allowed-tools`), automatic frontmatter scaffolding, `<skill-name>/SKILL.md` directory support (`references/`, `scripts/`, `assets/`), and **Progressive Disclosure** with the on-demand `read_skill` tool.
- **Dedicated chat header**: Provider, model ID, active mode, stream/approval state, and `tokens/context_size (X% filled)` live in a dedicated chat header directly beneath the top action buttons instead of inside chat messages.
- **Live compaction animation**: Pressing **Compact** (or `/compact`) renders an animated progress card with live spinner, progress bar, phase updates (analyzing, summarizing, applying), and token savings.


## What's New in v0.3.3

- **Stop Compaction Button**: Pressing `Compact` turns the button into a clickable red `Stop Compact` button (also cancellable via `/stop`) that aborts in-progress compaction cleanly without losing any conversation messages.
- **Virtual Workspace Creation, Image Import & Export (Standalone)**: Inside the `Workspace` modal (and `/workspace create ubuntu`, `/workspace import <tar> [tag]`, `/workspace export [tar]`), users can create an empty Ubuntu Docker/OCI virtual workspace with zero Docker daemon required, import their own `docker save` / OCI `.tar` or `.tar.gz` image, bind virtual workspaces per chat session, and export any chat's virtual workspace from the Workspace modal or `Chats` history modal (`Export WS`).
- **RTL & BiDi TUI Support (Persian, Arabic & Mixed Persian-English)**: Built-in pure-Python contextual letter shaping (including Persian `پ چ ژ گ ک ی`, Lam-Alef ligatures, and ZWNJ half-spaces) and UAX #9 compatible BiDi visual reordering with auto/RTL/LTR controls in Settings and `/rtl`, preserving code blocks and unshaped logical Unicode for Copy/Edit/LLM.
- **Boss / Manager Mode (`manager`) & Multi-Agent Team Control**: New built-in `manager` mode and `Team` control modal (`/manager`, `/agents`, `/agent ...`) where the user acts as Boss/Manager to spawn, direct, broadcast to, inspect, stop, and dismiss multiple worker agents operating concurrently on the same shared workspace (host or virtual OCI) with per-path write lock coordination.
- **Standalone & Lean Memory Management**: Zero new third-party dependencies (single standalone PyInstaller executable intact) with automatic reclamation of unused BiDi shaping caches, finished team worker contexts, idle OCI runtimes, and compaction buffers.
