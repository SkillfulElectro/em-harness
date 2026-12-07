"""Agent Skills (`SKILL.md`) resolution, validation, scaffolding, and progressive disclosure.

Implements the Agent Skills open standard (agentskills.io):
- Standard directory layout: `<skill-name>/SKILL.md` with optional `references/`, `scripts/`, `assets/`
- Validated YAML frontmatter (`name`, `description`, `license`, `compatibility`, `metadata`, `allowed-tools`)
- Progressive disclosure: discovery catalog (~100 tokens/skill) -> activation -> on-demand resource loading
- Lean `SKILL.md` body advisory (<= 500 lines recommended)
"""

from __future__ import annotations

import asyncio

from dataclasses import dataclass, field
import os
from pathlib import Path, PurePosixPath
import re
from typing import Any
from urllib.parse import unquote, urlparse

import httpx

from em_harness import __version__
from em_harness.security.paths import expand_workspace_variable
from em_harness.security.policy import SecurityPolicy
from em_harness.security.sanitizer import sanitize_terminal_text
from em_harness.security.secrets import SecretVault

MAX_SKILL_BYTES = 2 * 1024 * 1024  # 2 MiB per skill document
MAX_SKILL_DIR_FILES = 24
MAX_RECOMMENDED_SKILL_LINES = 500
MAX_SKILL_DESCRIPTION_CHARS = 1024
MAX_SKILL_COMPATIBILITY_CHARS = 500
PROGRESSIVE_INLINE_MAX_CHARS = 4000
PROGRESSIVE_INLINE_MAX_LINES = 120

_SKILL_NAME_CLEAN_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_KEBAB_CLEAN_RE = re.compile(r"[^a-z0-9-]+")
_AGENT_SKILL_NAME_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_FRONTMATTER_NAME_RE = re.compile(r"(?m)^name\s*:\s*['\"]?([a-zA-Z0-9._ -]+)['\"]?\s*$")
_WORD_RE = re.compile(r"[a-z0-9]{4,}")

_STOP_WORDS: frozenset[str] = frozenset(
    {
        "when",
        "with",
        "from",
        "that",
        "this",
        "these",
        "those",
        "your",
        "into",
        "about",
        "should",
        "would",
        "could",
        "using",
        "used",
        "uses",
        "user",
        "users",
        "asks",
        "asked",
        "only",
        "also",
        "more",
        "most",
        "such",
        "than",
        "then",
        "them",
        "they",
        "their",
        "have",
        "will",
        "skill",
        "skills",
        "agent",
        "mode",
        "file",
        "files",
        "help",
        "task",
        "tasks",
        "general",
    }
)

_PREFERRED_SKILL_FILENAMES: tuple[str, ...] = (
    "SKILL.md",
    "skill.md",
    "README.md",
    "readme.md",
    "prompt.md",
    "instructions.md",
)

_STANDARD_RESOURCE_DIRS: tuple[str, ...] = ("references", "scripts", "assets")


@dataclass(slots=True)
class SkillSpec:
    """Parsed Agent Skills (`SKILL.md`) specification and metadata."""

    name: str
    description: str
    body: str
    line_count: int
    license: str = ""
    compatibility: str = ""
    allowed_tools: list[str] = field(default_factory=list)
    metadata: dict[str, str] = field(default_factory=dict)
    has_frontmatter: bool = False
    bundled_resources: dict[str, list[str]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def is_large(self) -> bool:
        return len(self.body) > PROGRESSIVE_INLINE_MAX_CHARS or self.line_count > PROGRESSIVE_INLINE_MAX_LINES


def normalize_agent_skill_name(raw_name: str, fallback: str = "skill") -> str:
    """Normalize a skill identifier to Agent Skills standard kebab-case (1-64 lowercase chars)."""
    cleaned = raw_name.strip().lower()
    if cleaned.endswith((".md", ".markdown", ".txt")):
        cleaned = cleaned.rsplit(".", 1)[0]
    cleaned = cleaned.replace("_", "-").replace(".", "-").replace(" ", "-")
    cleaned = _KEBAB_CLEAN_RE.sub("-", cleaned)
    cleaned = re.sub(r"-{2,}", "-", cleaned).strip("-")
    if not cleaned:
        cleaned = fallback.lower()
    return cleaned[:64].strip("-") or "skill"


def sanitize_skill_name(raw_name: str, fallback: str = "skill") -> str:
    """Sanitize a derived or user-provided skill name into a valid resource identifier."""
    cleaned = raw_name.strip()
    if cleaned.lower().endswith((".md", ".markdown", ".txt")):
        cleaned = cleaned.rsplit(".", 1)[0]
    cleaned = _SKILL_NAME_CLEAN_RE.sub("-", cleaned).strip(".-_")
    cleaned = re.sub(r"-{2,}", "-", cleaned)
    if not cleaned:
        cleaned = fallback
    if not cleaned[0].isalnum():
        cleaned = f"s{cleaned}"
    return cleaned[:64]


def _unquote_yaml_scalar(raw: str) -> str:
    val = raw.strip()
    if len(val) >= 2 and ((val[0] == '"' and val[-1] == '"') or (val[0] == "'" and val[-1] == "'")):
        inner = val[1:-1]
        if val[0] == '"':
            inner = inner.replace('\\"', '"').replace("\\n", "\n").replace("\\\\", "\\")
        return inner.strip()
    return val


def parse_skill_frontmatter(markdown_text: str) -> tuple[dict[str, Any], str, bool]:
    """Parse YAML frontmatter block (`--- ... ---`) from a SKILL.md document.

    Returns ``(frontmatter_dict, body_markdown, had_frontmatter)``.
    """
    text = markdown_text.lstrip("\ufeff")
    stripped = text.lstrip()
    if not stripped.startswith("---"):
        return {}, text.strip(), False

    lines = stripped.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text.strip(), False

    end_idx = -1
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end_idx = i
            break
    if end_idx == -1:
        return {}, text.strip(), False

    fm_lines = lines[1:end_idx]
    body = "\n".join(lines[end_idx + 1 :]).strip()
    data: dict[str, Any] = {}

    idx = 0
    while idx < len(fm_lines):
        raw_line = fm_lines[idx]
        idx += 1
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        if raw_line.startswith((" ", "\t")):
            continue
        if ":" not in raw_line:
            continue
        key, rest = raw_line.split(":", 1)
        key = key.strip().lower()
        val = rest.strip()

        if val in {">", ">-", "|", "|-"}:
            block_lines: list[str] = []
            while idx < len(fm_lines):
                nxt = fm_lines[idx]
                if nxt.startswith((" ", "\t")):
                    block_lines.append(nxt.strip())
                    idx += 1
                elif not nxt.strip():
                    block_lines.append("")
                    idx += 1
                else:
                    break
            joiner = "\n" if val.startswith("|") else " "
            data[key] = joiner.join(line for line in block_lines if line or val.startswith("|")).strip()
        elif not val:
            # Nested key-value mapping (e.g. metadata: author/version)
            nested: dict[str, str] = {}
            while idx < len(fm_lines):
                nxt = fm_lines[idx]
                if nxt.startswith((" ", "\t")) and ":" in nxt:
                    nk, nv = nxt.strip().split(":", 1)
                    nested[nk.strip()] = _unquote_yaml_scalar(nv)
                    idx += 1
                elif not nxt.strip():
                    idx += 1
                else:
                    break
            data[key] = nested if nested else ""
        else:
            data[key] = _unquote_yaml_scalar(val)

    return data, body, True


def _extract_frontmatter_skill_name(markdown_text: str) -> str | None:
    fm, _body, had_fm = parse_skill_frontmatter(markdown_text)
    if had_fm and isinstance(fm.get("name"), str) and fm["name"].strip():
        candidate = sanitize_skill_name(fm["name"], fallback="")
        if candidate:
            return candidate
    stripped = markdown_text.lstrip()
    if not stripped.startswith("---"):
        return None
    parts = stripped.split("---", 2)
    if len(parts) < 3:
        return None
    m = _FRONTMATTER_NAME_RE.search(parts[1])
    if m:
        candidate = sanitize_skill_name(m.group(1), fallback="")
        if candidate:
            return candidate
    return None


def _derive_description_from_body(skill_name: str, body: str) -> str:
    """Derive a concise trigger-friendly description when a skill lacks frontmatter description."""
    for raw_line in body.splitlines():
        line = raw_line.strip().lstrip("#").strip()
        if not line or line.startswith(("```", "---")):
            continue
        if len(line) > 220:
            line = line[:217].rstrip() + "..."
        return f"Specialized guidance for {skill_name}: {line}"
    return f"Reusable instructions and workflow for {skill_name}."


def _yaml_quote(value: str) -> str:
    clean = " ".join(value.replace("\r", " ").splitlines()).strip()
    escaped = clean.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def ensure_skill_frontmatter(
    skill_name: str,
    markdown_text: str,
    *,
    description: str = "",
    license_name: str = "",
    compatibility: str = "",
    allowed_tools: str = "",
) -> str:
    """Ensure a skill document has valid Agent Skills (`SKILL.md`) YAML frontmatter.

    Preserves existing frontmatter & body intact; scaffolds compliant YAML frontmatter
    if missing, or fills in ``description`` when supplied and absent.
    """
    clean_text = markdown_text.strip()
    fm, body, had_fm = parse_skill_frontmatter(clean_text)
    std_name = normalize_agent_skill_name(skill_name)

    if had_fm:
        has_name = isinstance(fm.get("name"), str) and bool(fm["name"].strip())
        has_desc = isinstance(fm.get("description"), str) and bool(fm["description"].strip())
        if has_name and (has_desc or not description.strip()):
            return clean_text

        effective_name = str(fm.get("name") or std_name).strip() or std_name
        effective_desc = (
            str(fm.get("description") or "").strip()
            or description.strip()
            or _derive_description_from_body(effective_name, body)
        )
        effective_desc = effective_desc[:MAX_SKILL_DESCRIPTION_CHARS]
        header_lines = [
            "---",
            f"name: {effective_name}",
            f"description: {_yaml_quote(effective_desc)}",
        ]
        for opt_key, opt_override in (
            ("license", license_name),
            ("compatibility", compatibility),
            ("allowed-tools", allowed_tools),
        ):
            opt_val = str(fm.get(opt_key) or opt_override or "").strip()
            if opt_val:
                if opt_key == "compatibility":
                    opt_val = opt_val[:MAX_SKILL_COMPATIBILITY_CHARS]
                header_lines.append(f"{opt_key}: {_yaml_quote(opt_val)}")
        if isinstance(fm.get("metadata"), dict) and fm["metadata"]:
            header_lines.append("metadata:")
            for mk, mv in fm["metadata"].items():
                header_lines.append(f"  {mk}: {_yaml_quote(str(mv))}")
        header_lines.append("---")
        return "\n".join(header_lines) + "\n\n" + body

    effective_desc = (
        description.strip() or _derive_description_from_body(std_name, clean_text)
    )[:MAX_SKILL_DESCRIPTION_CHARS]
    header_lines = [
        "---",
        f"name: {std_name}",
        f"description: {_yaml_quote(effective_desc)}",
    ]
    if license_name.strip():
        header_lines.append(f"license: {_yaml_quote(license_name.strip())}")
    if compatibility.strip():
        header_lines.append(
            f"compatibility: {_yaml_quote(compatibility.strip()[:MAX_SKILL_COMPATIBILITY_CHARS])}"
        )
    if allowed_tools.strip():
        header_lines.append(f"allowed-tools: {_yaml_quote(allowed_tools.strip())}")
    header_lines.append("---")
    return "\n".join(header_lines) + "\n\n" + clean_text


def validate_skill_spec(spec: SkillSpec) -> list[str]:
    """Validate a parsed SkillSpec against Agent Skills (`agentskills.io`) best practices."""
    warnings: list[str] = []
    if not _AGENT_SKILL_NAME_RE.fullmatch(spec.name) or len(spec.name) > 64:
        warnings.append(
            f"Skill name '{spec.name}' should be 1-64 lowercase kebab-case chars (a-z, 0-9, '-')."
        )
    if not spec.description.strip():
        warnings.append("Missing frontmatter 'description' explaining what the skill does and when to use it.")
    elif len(spec.description) > MAX_SKILL_DESCRIPTION_CHARS:
        warnings.append(
            f"Description exceeds {MAX_SKILL_DESCRIPTION_CHARS} chars ({len(spec.description)})."
        )
    if spec.compatibility and len(spec.compatibility) > MAX_SKILL_COMPATIBILITY_CHARS:
        warnings.append(
            f"Compatibility field exceeds {MAX_SKILL_COMPATIBILITY_CHARS} chars."
        )
    if spec.line_count > MAX_RECOMMENDED_SKILL_LINES:
        warnings.append(
            f"SKILL.md body is {spec.line_count} lines (recommended <= {MAX_RECOMMENDED_SKILL_LINES}; "
            "move deep reference material into references/)."
        )
    return warnings


def extract_skill_spec(
    skill_name: str,
    markdown_text: str,
    *,
    bundled_resources: dict[str, list[str]] | None = None,
) -> SkillSpec:
    """Parse a stored skill Markdown string into a structured, validated ``SkillSpec``."""
    fm, body, had_fm = parse_skill_frontmatter(markdown_text)
    raw_name = str(fm.get("name") or skill_name).strip() or skill_name
    desc = str(fm.get("description") or "").strip()
    if not desc:
        desc = _derive_description_from_body(raw_name, body)
    raw_allowed = str(fm.get("allowed-tools") or "").strip()
    allowed_list = [tok for tok in raw_allowed.split() if tok] if raw_allowed else []
    meta_dict = fm.get("metadata") if isinstance(fm.get("metadata"), dict) else {}
    line_count = len(body.splitlines()) if body else 0

    spec = SkillSpec(
        name=raw_name,
        description=desc,
        body=body,
        line_count=line_count,
        license=str(fm.get("license") or "").strip(),
        compatibility=str(fm.get("compatibility") or "").strip(),
        allowed_tools=allowed_list,
        metadata={str(k): str(v) for k, v in (meta_dict or {}).items()},
        has_frontmatter=had_fm,
        bundled_resources=dict(bundled_resources or {}),
    )
    spec.warnings = validate_skill_spec(spec)
    return spec


def should_auto_activate_skill(spec: SkillSpec, user_query: str) -> bool:
    """Return True if ``user_query`` explicitly references or strongly triggers ``spec``."""
    query = user_query.strip().lower()
    if not query:
        return False
    norm_name = normalize_agent_skill_name(spec.name)
    # Explicit activation via /skill-name, @skill-name, or exact skill-name mention
    if f"/{norm_name}" in query or f"@{norm_name}" in query or norm_name in query:
        return True
    name_words = [w for w in norm_name.split("-") if len(w) >= 4 and w not in _STOP_WORDS]
    if name_words and all(w in query for w in name_words):
        return True
    query_tokens = set(_WORD_RE.findall(query)) - _STOP_WORDS
    desc_tokens = set(_WORD_RE.findall(spec.description.lower())) - _STOP_WORDS
    if not query_tokens or not desc_tokens:
        return False
    overlap = query_tokens & desc_tokens
    return len(overlap) >= 2


def discover_skill_resources(
    skill_dir: Path,
    *,
    policy: SecurityPolicy | None = None,
) -> dict[str, list[str]]:
    """Discover optional Agent Skills bundled resources (`references/`, `scripts/`, `assets/`)."""
    real_dir = Path(os.path.realpath(skill_dir))
    found: dict[str, list[str]] = {}
    for folder in _STANDARD_RESOURCE_DIRS:
        sub = real_dir / folder
        if not sub.is_dir():
            continue
        entries: list[str] = []
        for child in sorted(sub.rglob("*")):
            if not child.is_file():
                continue
            resolved_child = Path(os.path.realpath(child))
            try:
                rel = resolved_child.relative_to(real_dir).as_posix()
            except ValueError:
                continue
            if policy is not None:
                try:
                    policy.assert_path_not_protected(resolved_child)
                except Exception:
                    continue
            entries.append(rel)
            if len(entries) >= MAX_SKILL_DIR_FILES:
                break
        if entries:
            found[folder] = entries
    return found


def normalize_github_skill_url(url: str) -> tuple[str, str | None]:
    """Convert GitHub blob/tree skill URLs into raw Markdown URLs where applicable.

    Returns ``(resolved_url, derived_skill_name_hint)``.
    """
    parsed = urlparse(url)
    host = parsed.netloc.lower()
    path = parsed.path.rstrip("/")
    segments = [seg for seg in path.split("/") if seg]

    if host in {"github.com", "www.github.com"} and len(segments) >= 4:
        owner, repo, kind = segments[0], segments[1], segments[2]
        if kind == "blob" and len(segments) >= 5:
            branch = segments[3]
            file_rel = "/".join(segments[4:])
            leaf = PurePosixPath(file_rel).name
            parent = PurePosixPath(file_rel).parent.name
            hint = parent if leaf.lower() in {"skill.md", "readme.md"} and parent else leaf
            raw_url = f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}/{file_rel}"
            return raw_url, sanitize_skill_name(unquote(hint))
        if kind == "tree" and len(segments) >= 4:
            branch = segments[3]
            sub_rel = "/".join(segments[4:])
            hint = segments[-1] if len(segments) >= 5 else repo
            base = f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}"
            if sub_rel:
                base = f"{base}/{sub_rel}"
            # Return directory raw base marker (caller tries SKILL.md -> skill.md -> README.md)
            return f"{base}/SKILL.md", sanitize_skill_name(unquote(hint))

    leaf = PurePosixPath(path).name
    parent = PurePosixPath(path).parent.name
    if leaf.lower() in {"skill.md", "readme.md"} and parent:
        hint = parent
    elif leaf:
        hint = leaf
    else:
        hint = parsed.netloc.split(":")[0]
    return url, sanitize_skill_name(unquote(hint))


def looks_like_filesystem_path(
    raw_source: str,
    *,
    workspace: Path,
) -> Path | None:
    """If ``raw_source`` points to an existing local file or directory (or explicit path syntax), return it."""
    stripped = raw_source.strip()
    if not stripped or "\n" in stripped or "\r" in stripped:
        return None

    lowered = stripped.lower()
    if lowered.startswith("file://"):
        parsed = urlparse(stripped)
        if parsed.netloc and parsed.netloc not in {"", "localhost"}:
            raise ValueError("Remote hosts in file:// URIs are not permitted.")
        file_path = unquote(parsed.path)
        if len(file_path) >= 3 and file_path[0] == "/" and file_path[2] == ":" and file_path[1].isalpha():
            file_path = file_path[1:]
        return Path(os.path.realpath(Path(file_path).expanduser()))

    expanded = expand_workspace_variable(stripped, workspace)
    p = Path(expanded).expanduser()

    has_explicit_path_prefix = (
        stripped.startswith(("~", "./", "../", "/", ".\\", "..\\"))
        or "${workspace}" in stripped
        or (len(stripped) >= 3 and stripped[1] == ":" and stripped[2] in ("/", "\\"))
    )

    candidates: list[Path] = []
    if p.is_absolute():
        candidates.append(p)
    else:
        candidates.append(workspace / p)
        candidates.append(p)

    for cand in candidates:
        try:
            if cand.exists():
                return Path(os.path.realpath(cand))
        except OSError:
            continue

    if has_explicit_path_prefix:
        raise FileNotFoundError(f"Skill path does not exist: {stripped}")

    return None


def load_skill_from_directory(
    skill_dir: Path,
    *,
    policy: SecurityPolicy | None = None,
) -> tuple[str, str]:
    """Load a skill directory (prioritizing SKILL.md + bundled markdown references)."""
    real_dir = Path(os.path.realpath(skill_dir))
    if policy is not None:
        policy.assert_path_not_protected(real_dir)
    if not real_dir.is_dir():
        raise NotADirectoryError(f"Skill directory not found: {skill_dir}")

    primary_file: Path | None = None
    for fname in _PREFERRED_SKILL_FILENAMES:
        candidate = real_dir / fname
        if candidate.is_file():
            resolved_primary = Path(os.path.realpath(candidate))
            try:
                resolved_primary.relative_to(real_dir)
            except ValueError as exc:
                raise PermissionError(
                    f"Skill file '{fname}' escapes skill directory via symlink."
                ) from exc
            if policy is not None:
                policy.assert_path_not_protected(resolved_primary)
            primary_file = resolved_primary
            break

    md_files: list[Path] = []
    for path in sorted(real_dir.rglob("*.md")):
        if not path.is_file():
            continue
        resolved_child = Path(os.path.realpath(path))
        try:
            resolved_child.relative_to(real_dir)
        except ValueError:
            # Ignore symlinks escaping the skill directory
            continue
        if policy is not None:
            policy.assert_path_not_protected(resolved_child)
        md_files.append(resolved_child)
        if len(md_files) >= MAX_SKILL_DIR_FILES:
            break

    if primary_file is None and md_files:
        primary_file = md_files[0]

    if primary_file is None:
        raise ValueError(
            f"No Markdown skill file (e.g. SKILL.md or *.md) found in directory: {real_dir}"
        )

    if policy is not None:
        policy.assert_path_not_protected(primary_file)

    primary_raw = primary_file.read_bytes()[:MAX_SKILL_BYTES].decode("utf-8", errors="replace").strip()
    sections: list[str] = [primary_raw]
    total_bytes = len(primary_raw.encode("utf-8"))

    # Include compact sibling markdown references while keeping large references/ trees discoverable
    resources = discover_skill_resources(real_dir, policy=policy)
    for extra in md_files:
        if extra == primary_file:
            continue
        raw_bytes = extra.read_bytes()
        if total_bytes + len(raw_bytes) > MAX_SKILL_BYTES:
            break
        extra_text = raw_bytes.decode("utf-8", errors="replace").strip()
        if not extra_text:
            continue
        rel_label = extra.relative_to(real_dir).as_posix()
        sections.append(f"#### Reference: `{rel_label}`\n\n{extra_text}")
        total_bytes += len(raw_bytes)

    if resources:
        res_lines = ["#### Bundled Resources"]
        for bucket, rel_paths in sorted(resources.items()):
            res_lines.append(f"- `{bucket}/`: " + ", ".join(f"`{p}`" for p in rel_paths))
        sections.append("\n".join(res_lines))

    combined = "\n\n".join(s for s in sections if s).strip()
    if not combined:
        raise ValueError(f"Skill directory '{real_dir}' contains only empty Markdown files.")

    derived_name = _extract_frontmatter_skill_name(primary_raw) or sanitize_skill_name(real_dir.name)
    return derived_name, combined


def load_skill_from_file(
    skill_file: Path,
    *,
    policy: SecurityPolicy | None = None,
) -> tuple[str, str]:
    """Load a skill from a local file (Markdown/text or MarkItDown-converted document)."""
    real_file = Path(os.path.realpath(skill_file))
    if policy is not None:
        policy.assert_path_not_protected(real_file)
    if not real_file.is_file():
        raise FileNotFoundError(f"Skill file not found: {skill_file}")

    suffix = real_file.suffix.lower()
    if suffix in {".md", ".markdown", ".txt", ".rst", ".yaml", ".yml", ""}:
        body = real_file.read_bytes()[:MAX_SKILL_BYTES].decode("utf-8", errors="replace").strip()
    else:
        from markitdown import MarkItDown

        res = MarkItDown().convert(str(real_file))
        body = (res.text_content or "").strip()

    if not body:
        raise ValueError(f"Skill file '{real_file.name}' produced empty content.")

    if real_file.name.lower() in {"skill.md", "readme.md"} and real_file.parent.name:
        fallback_name = real_file.parent.name
    else:
        fallback_name = real_file.stem
    derived_name = _extract_frontmatter_skill_name(body) or sanitize_skill_name(fallback_name)
    return derived_name, body


async def fetch_skill_from_url(
    url: str,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    timeout_seconds: float = 20.0,
) -> tuple[str, str]:
    """Fetch a skill from an HTTP(S) URL (including GitHub tree/blob skill links)."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("Skill URL must start with http:// or https://.")

    normalized_url, name_hint = normalize_github_skill_url(url.strip())
    candidate_urls = [normalized_url]
    if normalized_url != url.strip() and normalized_url.endswith("/SKILL.md"):
        base = normalized_url[: -len("/SKILL.md")]
        candidate_urls.extend([f"{base}/skill.md", f"{base}/README.md", url.strip()])

    headers = {
        "User-Agent": f"em-harness/{__version__}",
        "Accept": "text/markdown,text/plain;q=0.95,text/html;q=0.8,*/*;q=0.5",
    }

    last_exc: Exception | None = None
    raw_bytes = b""
    content_type = ""
    final_url = normalized_url

    from em_harness.tools.fetch import _assert_not_metadata_url, _read_bounded_http_body

    async def _guard_request(request: httpx.Request) -> None:
        if request.url.scheme not in ("http", "https"):
            raise ValueError(f"Unsupported redirect scheme: {request.url.scheme!r}")
        _assert_not_metadata_url(str(request.url))

    async with httpx.AsyncClient(
        follow_redirects=True,
        timeout=timeout_seconds,
        transport=transport,
        event_hooks={"request": [_guard_request]},
    ) as client:

        for cand_url in candidate_urls:
            try:
                _assert_not_metadata_url(cand_url)
                async with client.stream("GET", cand_url, headers=headers) as resp:
                    if resp.status_code == 404 and cand_url != candidate_urls[-1]:
                        continue
                    resp.raise_for_status()
                    final_url = str(resp.url)
                    _assert_not_metadata_url(final_url)
                    raw_bytes = await _read_bounded_http_body(resp, MAX_SKILL_BYTES)
                    content_type = resp.headers.get("content-type", "")
                last_exc = None
                break
            except Exception as exc:
                last_exc = exc
                continue

    if last_exc is not None:
        raise last_exc

    ct_low = content_type.split(";", 1)[0].strip().lower()
    url_path_low = urlparse(final_url).path.lower()
    is_plain_markdown = (
        ct_low in {"text/markdown", "text/x-markdown", "text/plain"}
        or url_path_low.endswith((".md", ".markdown", ".txt"))
    ) and "text/html" not in ct_low

    if is_plain_markdown:
        body = raw_bytes.decode("utf-8", errors="replace").strip()
    else:
        import io
        from markitdown import MarkItDown, StreamInfo

        converter = MarkItDown()
        ext = PurePosixPath(urlparse(final_url).path).suffix or None
        sinfo = StreamInfo(mimetype=ct_low or None, extension=ext, charset="utf-8", url=final_url)
        try:
            conv = await asyncio.to_thread(
                converter.convert_stream, io.BytesIO(raw_bytes), stream_info=sinfo
            )
            body = (conv.text_content or "").strip()
        except Exception:
            body = raw_bytes.decode("utf-8", errors="replace").strip()

    if not body:
        raise ValueError(f"Fetched skill URL '{url}' returned empty content.")

    derived_name = _extract_frontmatter_skill_name(body) or (name_hint or "remote-skill")
    return sanitize_skill_name(derived_name), body


async def resolve_skill_input(
    *,
    skill_name: str,
    source_or_content: str,
    description: str = "",
    workspace: Path,
    vault: SecretVault,
    policy: SecurityPolicy | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[str, str, str]:
    """Resolve a skill from an HTTP(S) URL, local skill directory/file path, or inline Markdown.

    Enforces Agent Skills (`SKILL.md`) best practices:
    - Auto-derives kebab-case skill name from YAML frontmatter, directory name, or URL path
    - Scaffolds valid YAML frontmatter (`name` + trigger `description`) if missing
    - Redacts secrets and strips terminal escape sequences

    Returns ``(resolved_skill_name, sanitized_markdown_body, source_kind)`` where
    ``source_kind`` is ``'url'``, ``'directory'``, ``'file'``, or ``'inline'``.
    """
    raw_name = skill_name.strip()
    raw_source = source_or_content.strip()
    raw_desc = description.strip()

    # Convenience: if user pasted a URL or path into the first box and left the second blank
    if not raw_source and raw_name:
        if raw_name.lower().startswith(("http://", "https://", "file://")) or looks_like_filesystem_path(
            raw_name, workspace=workspace
        ) is not None:
            raw_source = raw_name
            raw_name = ""

    if not raw_source:
        raise ValueError(
            "Provide SKILL.md Markdown instructions, an http(s):// URL, or a path to a skill directory/file."
        )

    lowered = raw_source.lower()
    if lowered.startswith(("http://", "https://")):
        derived_name, body = await fetch_skill_from_url(raw_source, transport=transport)
        source_kind = "url"
    else:
        local_path = looks_like_filesystem_path(raw_source, workspace=workspace)
        if local_path is not None:
            if local_path.is_dir():
                derived_name, body = load_skill_from_directory(local_path, policy=policy)
                source_kind = "directory"
            else:
                derived_name, body = load_skill_from_file(local_path, policy=policy)
                source_kind = "file"
        else:
            if not raw_name:
                # Allow frontmatter-only inline SKILL.md to supply its own name!
                fm_name = _extract_frontmatter_skill_name(raw_source)
                if fm_name:
                    derived_name = fm_name
                else:
                    raise ValueError(
                        "Enter a kebab-case skill name (or include YAML frontmatter `name:`) when "
                        "providing inline Markdown instructions."
                    )
            else:
                derived_name = sanitize_skill_name(raw_name)
            body = raw_source
            source_kind = "inline"

    final_name = sanitize_skill_name(raw_name) if raw_name else derived_name
    clean_body = sanitize_terminal_text(vault.redact(body)).strip()
    if not clean_body:
        raise ValueError("Resolved skill content cannot be empty.")
    clean_desc = sanitize_terminal_text(vault.redact(raw_desc)).strip() if raw_desc else ""
    standardized_body = ensure_skill_frontmatter(final_name, clean_body, description=clean_desc)
    return final_name, standardized_body, source_kind
