"""Built-in AST & NetworkX CodeGraph toolkit for EM Harness.

Constructs an incremental, multi-language Code Knowledge Graph (files, symbols,
imports, call edges, inheritance/implementation edges, PageRank centrality,
blast-radius impact analysis, shortest dependency paths, and circular import
detection) using official `tree-sitter` grammars + `networkx`, with automatic
pure-Python `ast` and regex fallbacks.

All operations are strictly read-only, confined to `${workspace}`, secret-redacted,
and enabled by default in `agent` and `explorer` modes.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from dataclasses import dataclass, field
import gc
import hashlib
import os
from pathlib import Path
import re
from typing import Any

import networkx as nx

from em_harness.llm.base import ToolDefinition
from em_harness.security.paths import PathSecurityError, resolve_within_workspace
from em_harness.security.policy import SecurityPolicy
from em_harness.security.sanitizer import sanitize_terminal_text
from em_harness.security.secrets import SecretVault

CODEGRAPH_TOOLS: frozenset[str] = frozenset(
    {
        "codegraph_index",
        "codegraph_repo_map",
        "codegraph_find_symbol",
        "codegraph_get_callers_callees",
        "codegraph_impact_analysis",
        "codegraph_file_outline",
        "codegraph_dependency_path",
    }
)

DEFAULT_EXCLUDE_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "node_modules",
        "__pycache__",
        ".venv",
        "venv",
        ".tox",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "dist",
        "build",
        "target",
        ".next",
        ".nuxt",
        "coverage",
        ".eggs",
        ".idea",
        ".vscode",
    }
)

MAX_CODEGRAPH_FILES = 2_500
MAX_FILE_BYTES = 1_500_000  # 1.5 MB per source file

EXT_TO_LANGUAGE: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".tsx": "tsx",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".c": "c",
    ".h": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".hh": "cpp",
    ".rb": "ruby",
    ".php": "php",
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".swift": "swift",
    ".cs": "csharp",
}

_TS_GRAMMAR_CACHE: dict[str, Any] = {}
_TS_UNAVAILABLE: set[str] = set()


def _load_tree_sitter_parser(language: str) -> Any | None:
    """Lazily load an official tree-sitter Parser for *language* if installed."""
    if language in _TS_UNAVAILABLE:
        return None
    if language in _TS_GRAMMAR_CACHE:
        return _TS_GRAMMAR_CACHE[language]
    try:
        import tree_sitter
    except ImportError:
        _TS_UNAVAILABLE.add(language)
        return None

    loader_map: dict[str, tuple[str, str]] = {
        "python": ("tree_sitter_python", "language"),
        "javascript": ("tree_sitter_javascript", "language"),
        "typescript": ("tree_sitter_typescript", "language_typescript"),
        "tsx": ("tree_sitter_typescript", "language_tsx"),
        "go": ("tree_sitter_go", "language"),
        "rust": ("tree_sitter_rust", "language"),
        "java": ("tree_sitter_java", "language"),
        "c": ("tree_sitter_c", "language"),
        "cpp": ("tree_sitter_cpp", "language"),
    }
    spec = loader_map.get(language)
    if spec is None:
        _TS_UNAVAILABLE.add(language)
        return None
    mod_name, attr_name = spec
    try:
        mod = __import__(mod_name)
        lang_fn = getattr(mod, attr_name)
        lang = tree_sitter.Language(lang_fn())
        parser = tree_sitter.Parser(lang)
        _TS_GRAMMAR_CACHE[language] = parser
        return parser
    except Exception:
        _TS_UNAVAILABLE.add(language)
        return None


def get_available_tree_sitter_languages() -> list[str]:
    """Return sorted list of languages whose tree-sitter grammar is currently loadable."""
    supported = ("python", "javascript", "typescript", "tsx", "go", "rust", "java", "c", "cpp")
    return [lang for lang in supported if _load_tree_sitter_parser(lang) is not None]


@dataclass(slots=True)
class SymbolRecord:
    node_id: str
    name: str
    qualname: str
    kind: str  # function, method, class, struct, interface, trait, enum, impl
    file_path: str
    start_line: int
    end_line: int
    signature: str
    language: str
    parent_qualname: str = ""
    docstring: str = ""
    complexity: int = 1
    calls: list[str] = field(default_factory=list)
    bases: list[str] = field(default_factory=list)


@dataclass(slots=True)
class FileParseResult:
    rel_path: str
    language: str
    mtime_ns: int
    size: int
    sha1: str
    line_count: int
    parser_backend: str  # "tree-sitter", "python-ast", or "regex"
    imports: list[str] = field(default_factory=list)
    symbols: list[SymbolRecord] = field(default_factory=list)


def _node_text(source_bytes: bytes, node: Any) -> str:
    return source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _first_line(text: str, max_len: int = 140) -> str:
    line = text.strip().splitlines()[0].strip() if text.strip() else ""
    if len(line) > max_len:
        return line[: max_len - 3] + "..."
    return line


def _extract_python_ast(
    rel_path: str,
    source_text: str,
    *,
    mtime_ns: int,
    size: int,
    sha1: str,
) -> FileParseResult:
    """High-precision Python AST extractor (used as fast fallback or enrichment)."""
    lines = source_text.splitlines()
    imports: list[str] = []
    symbols: list[SymbolRecord] = []

    try:
        tree = ast.parse(source_text, filename=rel_path)
    except SyntaxError:
        return _extract_regex(
            rel_path,
            "python",
            source_text,
            mtime_ns=mtime_ns,
            size=size,
            sha1=sha1,
        )

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name:
                    imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            prefix = "." * node.level
            if mod:
                imports.append(f"{prefix}{mod}")
            elif prefix:
                for alias in node.names:
                    imports.append(f"{prefix}{alias.name}")

    def _collect_calls_and_complexity(fn_node: ast.AST) -> tuple[list[str], int]:
        calls: list[str] = []
        complexity = 1
        for sub in ast.walk(fn_node):
            if isinstance(sub, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler, ast.With, ast.AsyncWith, ast.IfExp)):
                complexity += 1
            elif isinstance(sub, ast.BoolOp):
                complexity += max(0, len(sub.values) - 1)
            elif isinstance(sub, ast.Call):
                callee = ""
                if isinstance(sub.func, ast.Name):
                    callee = sub.func.id
                elif isinstance(sub.func, ast.Attribute):
                    callee = sub.func.attr
                if callee and callee not in calls:
                    calls.append(callee)
        return calls, complexity

    def _visit_body(stmts: list[ast.stmt], parent_qname: str = "") -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.ClassDef):
                qname = f"{parent_qname}.{stmt.name}" if parent_qname else stmt.name
                bases: list[str] = []
                for b in stmt.bases:
                    try:
                        bases.append(ast.unparse(b))
                    except Exception:
                        if isinstance(b, ast.Name):
                            bases.append(b.id)
                        elif isinstance(b, ast.Attribute):
                            bases.append(b.attr)
                sig_line = lines[stmt.lineno - 1].strip() if 0 < stmt.lineno <= len(lines) else f"class {stmt.name}"
                doc = (ast.get_docstring(stmt) or "").splitlines()[0] if ast.get_docstring(stmt) else ""
                symbols.append(
                    SymbolRecord(
                        node_id=f"sym:{rel_path}::{qname}",
                        name=stmt.name,
                        qualname=qname,
                        kind="class",
                        file_path=rel_path,
                        start_line=stmt.lineno,
                        end_line=getattr(stmt, "end_lineno", stmt.lineno) or stmt.lineno,
                        signature=sig_line[:160],
                        language="python",
                        parent_qualname=parent_qname,
                        docstring=doc[:160],
                        complexity=1,
                        calls=[],
                        bases=bases,
                    )
                )
                _visit_body(stmt.body, qname)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qname = f"{parent_qname}.{stmt.name}" if parent_qname else stmt.name
                kind = "method" if parent_qname else "function"
                sig_line = lines[stmt.lineno - 1].strip() if 0 < stmt.lineno <= len(lines) else f"def {stmt.name}"
                doc = (ast.get_docstring(stmt) or "").splitlines()[0] if ast.get_docstring(stmt) else ""
                calls, complexity = _collect_calls_and_complexity(stmt)
                symbols.append(
                    SymbolRecord(
                        node_id=f"sym:{rel_path}::{qname}",
                        name=stmt.name,
                        qualname=qname,
                        kind=kind,
                        file_path=rel_path,
                        start_line=stmt.lineno,
                        end_line=getattr(stmt, "end_lineno", stmt.lineno) or stmt.lineno,
                        signature=sig_line[:160],
                        language="python",
                        parent_qualname=parent_qname,
                        docstring=doc[:160],
                        complexity=complexity,
                        calls=calls,
                        bases=[],
                    )
                )

    _visit_body(tree.body)
    return FileParseResult(
        rel_path=rel_path,
        language="python",
        mtime_ns=mtime_ns,
        size=size,
        sha1=sha1,
        line_count=len(lines),
        parser_backend="python-ast",
        imports=list(dict.fromkeys(imports)),
        symbols=symbols,
    )


_TS_DEF_NODE_TYPES: dict[str, str] = {
    "function_definition": "function",
    "function_declaration": "function",
    "function_item": "function",
    "method_definition": "method",
    "method_declaration": "method",
    "class_definition": "class",
    "class_declaration": "class",
    "interface_declaration": "interface",
    "type_alias_declaration": "type",
    "struct_item": "struct",
    "struct_specifier": "struct",
    "trait_item": "trait",
    "enum_item": "enum",
    "enum_declaration": "enum",
    "impl_item": "impl",
    "type_spec": "type",
}

_TS_IMPORT_NODE_TYPES: frozenset[str] = frozenset(
    {
        "import_statement",
        "import_from_statement",
        "import_declaration",
        "use_declaration",
        "preproc_include",
    }
)

_TS_CALL_NODE_TYPES: frozenset[str] = frozenset(
    {
        "call",
        "call_expression",
        "method_invocation",
    }
)

_TS_BRANCH_NODE_TYPES: frozenset[str] = frozenset(
    {
        "if_statement",
        "if_expression",
        "for_statement",
        "for_in_statement",
        "while_statement",
        "match_arm",
        "switch_case",
        "case_clause",
        "catch_clause",
        "except_clause",
        "conditional_expression",
        "ternary_expression",
    }
)

_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _extract_ts_name(node: Any, source_bytes: bytes) -> str:
    for field_name in ("name", "declarator", "type"):
        child = node.child_by_field_name(field_name)
        if child is not None:
            txt = _node_text(source_bytes, child).strip()
            if field_name == "declarator":
                # C/C++ function_declarator -> extract identifier before '('
                head = txt.split("(", 1)[0].strip()
                m = list(_IDENT_RE.finditer(head))
                if m:
                    return m[-1].group(0)
            else:
                m = _IDENT_RE.search(txt)
                if m:
                    return m.group(0)
    for ch in node.children:
        if ch.type in {"identifier", "type_identifier", "property_identifier", "field_identifier"}:
            return _node_text(source_bytes, ch).strip()
    return ""


def _extract_ts_calls_and_complexity(node: Any, source_bytes: bytes) -> tuple[list[str], int]:
    calls: list[str] = []
    seen: set[str] = set()
    complexity = 1
    stack = [node]
    while stack:
        cur = stack.pop()
        ctype = cur.type
        if ctype in _TS_BRANCH_NODE_TYPES:
            complexity += 1
        if ctype in _TS_CALL_NODE_TYPES:
            fn_node = cur.child_by_field_name("function") or cur.child_by_field_name("name")
            if fn_node is None and cur.children:
                fn_node = cur.children[0]
            if fn_node is not None:
                raw = _node_text(source_bytes, fn_node).strip()
                # Extract leaf symbol name (e.g., obj.foo -> foo, mod::bar -> bar)
                parts = re.split(r"(?:\.|::|->)", raw)
                leaf = parts[-1].strip() if parts else ""
                m = _IDENT_RE.fullmatch(leaf)
                if m and leaf not in seen:
                    seen.add(leaf)
                    calls.append(leaf)
        for ch in cur.children:
            stack.append(ch)
    return calls, complexity


def _extract_ts_bases(node: Any, source_bytes: bytes) -> list[str]:
    bases: list[str] = []
    for field_name in ("superclasses", "superclass", "interfaces", "heritage"):
        ch = node.child_by_field_name(field_name)
        if ch is not None:
            raw = _node_text(source_bytes, ch)
            for m in _IDENT_RE.finditer(raw):
                tok = m.group(0)
                if tok not in {"extends", "implements", "public", "private", "protected", "virtual"} and tok not in bases:
                    bases.append(tok)
    for ch in node.children:
        if ch.type in {"class_heritage", "extends_clause", "implements_clause", "base_class_clause", "argument_list"}:
            raw = _node_text(source_bytes, ch)
            for m in _IDENT_RE.finditer(raw):
                tok = m.group(0)
                if tok not in {"extends", "implements", "public", "private", "protected", "virtual"} and tok not in bases:
                    bases.append(tok)
    return bases[:8]


def _extract_ts_import_targets(node: Any, source_bytes: bytes) -> list[str]:
    raw = _node_text(source_bytes, node).strip()
    targets: list[str] = []
    # Quoted imports (JS/TS/Go/C/C++): import ... from "foo", #include "foo.h"
    for m in re.finditer(r'["\'<]([^"\'<>]+)["\'>]', raw):
        val = m.group(1).strip()
        if val and val not in targets:
            targets.append(val)
    if targets:
        return targets
    # Python / Java / Rust unquoted imports
    if raw.startswith("from "):
        m = re.match(r"from\s+([.\w]+)\s+import", raw)
        if m:
            targets.append(m.group(1))
    elif raw.startswith("import "):
        rest = raw[len("import ") :].rstrip(";").strip()
        for part in rest.split(","):
            tok = part.strip().split(" as ")[0].strip()
            if tok:
                targets.append(tok)
    elif raw.startswith("use "):
        rest = raw[len("use ") :].rstrip(";").strip()
        if rest:
            targets.append(rest.split("{", 1)[0].rstrip(":"))
    return targets


def _extract_tree_sitter(
    rel_path: str,
    language: str,
    source_bytes: bytes,
    *,
    parser: Any,
    mtime_ns: int,
    size: int,
    sha1: str,
) -> FileParseResult:
    """Multi-language AST extraction using official tree-sitter parsers."""
    tree = parser.parse(source_bytes)
    root = tree.root_node
    line_count = source_bytes.count(b"\n") + (1 if source_bytes else 0)
    imports: list[str] = []
    symbols: list[SymbolRecord] = []

    def _walk(node: Any, parent_qname: str = "") -> None:
        ntype = node.type
        if ntype in _TS_IMPORT_NODE_TYPES:
            for tgt in _extract_ts_import_targets(node, source_bytes):
                if tgt not in imports:
                    imports.append(tgt)
            return

        if ntype in _TS_DEF_NODE_TYPES:
            kind = _TS_DEF_NODE_TYPES[ntype]
            name = _extract_ts_name(node, source_bytes)
            if name:
                if kind == "function" and parent_qname:
                    kind = "method"
                qname = f"{parent_qname}.{name}" if parent_qname else name
                start_line = int(node.start_point[0]) + 1
                end_line = int(node.end_point[0]) + 1
                sig = _first_line(_node_text(source_bytes, node))
                calls: list[str] = []
                complexity = 1
                bases: list[str] = []
                if kind in {"function", "method"}:
                    calls, complexity = _extract_ts_calls_and_complexity(node, source_bytes)
                elif kind in {"class", "struct", "interface", "trait", "impl"}:
                    bases = _extract_ts_bases(node, source_bytes)

                symbols.append(
                    SymbolRecord(
                        node_id=f"sym:{rel_path}::{qname}",
                        name=name,
                        qualname=qname,
                        kind=kind,
                        file_path=rel_path,
                        start_line=start_line,
                        end_line=end_line,
                        signature=sig,
                        language=language,
                        parent_qualname=parent_qname,
                        complexity=complexity,
                        calls=calls,
                        bases=bases,
                    )
                )
                if kind in {"class", "struct", "interface", "trait", "impl"}:
                    for ch in node.children:
                        _walk(ch, qname)
                    return

        for ch in node.children:
            _walk(ch, parent_qname)

    _walk(root)
    return FileParseResult(
        rel_path=rel_path,
        language=language,
        mtime_ns=mtime_ns,
        size=size,
        sha1=sha1,
        line_count=line_count,
        parser_backend="tree-sitter",
        imports=imports,
        symbols=symbols,
    )


_REGEX_DEF_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("class", re.compile(r"^\s*(?:export\s+)?(?:abstract\s+)?(?:class|struct|interface|trait|enum)\s+([A-Za-z_][A-Za-z0-9_]*)")),
    ("function", re.compile(r"^\s*(?:export\s+)?(?:async\s+)?(?:def|fn|func|function)\s+([A-Za-z_][A-Za-z0-9_]*)")),
)
_REGEX_IMPORT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^\s*(?:from\s+([.\w]+)\s+import|import\s+([.\w\"'/-]+))"),
    re.compile(r'^\s*(?:require|use|include)\s*[("\']?\s*([A-Za-z0-9_./:-]+)'),
)


def _extract_regex(
    rel_path: str,
    language: str,
    source_text: str,
    *,
    mtime_ns: int,
    size: int,
    sha1: str,
) -> FileParseResult:
    """Lightweight regex fallback for languages without an installed tree-sitter grammar."""
    lines = source_text.splitlines()
    imports: list[str] = []
    symbols: list[SymbolRecord] = []
    for idx, line in enumerate(lines, start=1):
        for imp_re in _REGEX_IMPORT_PATTERNS:
            m = imp_re.match(line)
            if m:
                val = next((g for g in m.groups() if g), "").strip("\"' ")
                if val and val not in imports:
                    imports.append(val)
        for kind, def_re in _REGEX_DEF_PATTERNS:
            m = def_re.match(line)
            if m:
                name = m.group(1)
                symbols.append(
                    SymbolRecord(
                        node_id=f"sym:{rel_path}::{name}",
                        name=name,
                        qualname=name,
                        kind=kind,
                        file_path=rel_path,
                        start_line=idx,
                        end_line=idx,
                        signature=line.strip()[:160],
                        language=language,
                    )
                )
                break
    return FileParseResult(
        rel_path=rel_path,
        language=language,
        mtime_ns=mtime_ns,
        size=size,
        sha1=sha1,
        line_count=len(lines),
        parser_backend="regex",
        imports=imports,
        symbols=symbols,
    )


class CodeGraphEngine:
    """Incremental, multi-language AST + NetworkX Code Knowledge Graph engine."""

    def __init__(self, workspace: Path, *, policy: SecurityPolicy | None = None) -> None:
        self.workspace = workspace.expanduser().resolve()
        self.policy = policy
        self._file_cache: dict[str, FileParseResult] = {}
        self.graph: nx.DiGraph = nx.DiGraph()
        self._pagerank: dict[str, float] = {}
        self._symbol_by_id: dict[str, SymbolRecord] = {}
        self._symbols_by_name: dict[str, list[SymbolRecord]] = defaultdict(list)
        self._indexed: bool = False

    def clear_caches(self) -> bool:
        had = bool(self._file_cache or self.graph.number_of_nodes())
        self._file_cache.clear()
        self.graph.clear()
        self._pagerank.clear()
        self._symbol_by_id.clear()
        self._symbols_by_name.clear()
        self._indexed = False
        if had:
            gc.collect()
        return had

    def set_workspace(self, workspace: Path) -> None:
        resolved = workspace.expanduser().resolve()
        if resolved != self.workspace:
            self.workspace = resolved
            self.clear_caches()

    def _discover_source_files(self, root: Path, *, max_files: int = MAX_CODEGRAPH_FILES) -> list[Path]:
        discovered: list[Path] = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(
                d for d in dirnames if d not in DEFAULT_EXCLUDE_DIRS and not d.startswith(".em-harness")
            )
            for fname in sorted(filenames):
                ext = Path(fname).suffix.lower()
                if ext not in EXT_TO_LANGUAGE:
                    continue
                full = Path(dirpath) / fname
                try:
                    if self.policy is not None:
                        self.policy.assert_path_not_protected(full)
                    st = full.stat()
                    if st.st_size > MAX_FILE_BYTES:
                        continue
                except Exception:
                    continue
                discovered.append(full)
                if len(discovered) >= max_files:
                    return discovered
        return discovered

    def _parse_file(self, full_path: Path, rel_path: str) -> FileParseResult | None:
        try:
            st = full_path.stat()
        except OSError:
            return None
        cached = self._file_cache.get(rel_path)
        if cached is not None and cached.mtime_ns == st.st_mtime_ns and cached.size == st.st_size:
            return cached

        try:
            raw_bytes = full_path.read_bytes()
        except OSError:
            return None
        if b"\x00" in raw_bytes[:4096]:
            return None

        language = EXT_TO_LANGUAGE.get(full_path.suffix.lower(), "unknown")
        sha1 = hashlib.sha1(raw_bytes).hexdigest()[:12]
        if language == "python":
            # Python AST gives docstrings, exact qualified names, and call/base resolution;
            # fall back to tree-sitter if SyntaxError occurs on partial/invalid Python.
            source_text = raw_bytes.decode("utf-8", errors="replace")
            try:
                ast.parse(source_text, filename=rel_path)
                res = _extract_python_ast(
                    rel_path,
                    source_text,
                    mtime_ns=st.st_mtime_ns,
                    size=st.st_size,
                    sha1=sha1,
                )
            except SyntaxError:
                parser = _load_tree_sitter_parser("python")
                if parser is not None:
                    res = _extract_tree_sitter(
                        rel_path,
                        language,
                        raw_bytes,
                        parser=parser,
                        mtime_ns=st.st_mtime_ns,
                        size=st.st_size,
                        sha1=sha1,
                    )
                else:
                    res = _extract_regex(
                        rel_path,
                        language,
                        source_text,
                        mtime_ns=st.st_mtime_ns,
                        size=st.st_size,
                        sha1=sha1,
                    )
        else:
            parser = _load_tree_sitter_parser(language)
            if parser is not None:
                res = _extract_tree_sitter(
                    rel_path,
                    language,
                    raw_bytes,
                    parser=parser,
                    mtime_ns=st.st_mtime_ns,
                    size=st.st_size,
                    sha1=sha1,
                )
            else:
                res = _extract_regex(
                    rel_path,
                    language,
                    raw_bytes.decode("utf-8", errors="replace"),
                    mtime_ns=st.st_mtime_ns,
                    size=st.st_size,
                    sha1=sha1,
                )

        self._file_cache[rel_path] = res
        return res

    def _resolve_import_to_file(self, src_rel: str, imp: str, all_files: set[str]) -> str | None:
        cleaned = imp.strip()
        if not cleaned:
            return None
        # Relative JS/TS/C/Python imports
        src_dir = Path(src_rel).parent
        if cleaned.startswith("."):
            # Handle Python relative imports like .utils or ..core.auth
            if "/" not in cleaned and not cleaned.endswith((".js", ".ts", ".py", ".h")):
                dots = len(cleaned) - len(cleaned.lstrip("."))
                rest = cleaned[dots:]
                base = src_dir
                for _ in range(max(0, dots - 1)):
                    base = base.parent
                rel_mod = Path(*rest.split(".")) if rest else Path()
                for suffix in (".py", "/__init__.py"):
                    cand = (base / (str(rel_mod) + suffix)).as_posix().lstrip("./")
                    if cand in all_files:
                        return cand
            else:
                base_cand = os.path.normpath((src_dir / cleaned).as_posix()).replace("\\", "/")
                for suffix in ("", ".ts", ".tsx", ".js", ".jsx", ".py", ".h", ".hpp", "/index.ts", "/index.js"):
                    cand = (base_cand + suffix).lstrip("./")
                    if cand in all_files:
                        return cand
            return None

        # Dotted module path (Python/Java/Rust) or slash path (Go/JS)
        mod_path = cleaned.replace("::", "/").replace(".", "/")
        for suffix in (".py", "/__init__.py", ".ts", ".tsx", ".js", ".go", ".rs", ".java", ".h", ".hpp", ""):
            cand = mod_path + suffix
            if cand in all_files:
                return cand
            # Match under src/<cand> (common Python/JS/Rust layout)
            src_cand = f"src/{cand}"
            if src_cand in all_files:
                return src_cand
        return None

    def index(
        self,
        *,
        subpath: str = ".",
        force_rebuild: bool = False,
        max_files: int = MAX_CODEGRAPH_FILES,
    ) -> dict[str, Any]:
        """Build or incrementally refresh the AST + NetworkX code graph."""
        target = resolve_within_workspace(self.workspace, subpath)
        if self.policy is not None:
            self.policy.assert_path_not_protected(target)
        if not target.exists():
            raise FileNotFoundError(f"Path does not exist in workspace: {subpath}")

        if force_rebuild:
            self._file_cache.clear()

        files = [target] if target.is_file() else self._discover_source_files(target, max_files=max_files)
        current_rels: set[str] = set()
        parsed_count = 0
        reused_count = 0
        lang_counts: dict[str, int] = defaultdict(int)
        backend_counts: dict[str, int] = defaultdict(int)

        for full in files:
            try:
                rel = full.relative_to(self.workspace).as_posix()
            except ValueError:
                continue
            current_rels.add(rel)
            was_cached = rel in self._file_cache
            prev = self._file_cache.get(rel)
            res = self._parse_file(full, rel)
            if res is None:
                continue
            if was_cached and prev is res:
                reused_count += 1
            else:
                parsed_count += 1
            lang_counts[res.language] += 1
            backend_counts[res.parser_backend] += 1

        # Drop deleted files when indexing workspace root
        if target == self.workspace:
            for stale in list(self._file_cache.keys()):
                if stale not in current_rels:
                    del self._file_cache[stale]

        self._rebuild_graph()
        self._indexed = True

        # Detect circular file imports (bounded)
        file_subgraph = nx.DiGraph(
            (u, v)
            for u, v, d in self.graph.edges(data=True)
            if d.get("relation") == "IMPORTS" and u.startswith("file:") and v.startswith("file:")
        )
        cycles: list[list[str]] = []
        try:
            for cyc in nx.simple_cycles(file_subgraph):
                cycles.append([n.removeprefix("file:") for n in cyc])
                if len(cycles) >= 10:
                    break
        except Exception:
            pass

        top_hubs = self._top_ranked_symbols(limit=10)
        return {
            "workspace": str(self.workspace),
            "files_indexed": len(self._file_cache),
            "files_parsed": parsed_count,
            "files_cached": reused_count,
            "symbols_indexed": len(self._symbol_by_id),
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
            "languages": dict(sorted(lang_counts.items())),
            "parser_backends": dict(sorted(backend_counts.items())),
            "circular_imports": cycles,
            "top_symbols": [
                {
                    "qualname": s.qualname,
                    "kind": s.kind,
                    "file": s.file_path,
                    "line": s.start_line,
                    "pagerank": round(self._pagerank.get(s.node_id, 0.0), 6),
                }
                for s in top_hubs
            ],
        }

    def _rebuild_graph(self) -> None:
        g = nx.DiGraph()
        sym_by_id: dict[str, SymbolRecord] = {}
        sym_by_name: dict[str, list[SymbolRecord]] = defaultdict(list)
        all_files = set(self._file_cache.keys())
        file_imports_map: dict[str, set[str]] = defaultdict(set)

        for rel, fres in self._file_cache.items():
            fnode = f"file:{rel}"
            g.add_node(
                fnode,
                node_type="file",
                path=rel,
                language=fres.language,
                lines=fres.line_count,
            )
            for sym in fres.symbols:
                sym_by_id[sym.node_id] = sym
                sym_by_name[sym.name].append(sym)
                g.add_node(
                    sym.node_id,
                    node_type="symbol",
                    name=sym.name,
                    qualname=sym.qualname,
                    kind=sym.kind,
                    file=sym.file_path,
                    start_line=sym.start_line,
                    end_line=sym.end_line,
                    signature=sym.signature,
                    complexity=sym.complexity,
                )
                if sym.parent_qualname:
                    parent_id = f"sym:{rel}::{sym.parent_qualname}"
                    if parent_id in sym_by_id:
                        g.add_edge(parent_id, sym.node_id, relation="CONTAINS")
                    else:
                        g.add_edge(fnode, sym.node_id, relation="CONTAINS")
                else:
                    g.add_edge(fnode, sym.node_id, relation="CONTAINS")

        # Resolve file-level IMPORTS
        for rel, fres in self._file_cache.items():
            fnode = f"file:{rel}"
            for imp in fres.imports:
                target_file = self._resolve_import_to_file(rel, imp, all_files)
                if target_file and target_file != rel:
                    file_imports_map[rel].add(target_file)
                    g.add_edge(fnode, f"file:{target_file}", relation="IMPORTS")

        # Resolve CALLS and INHERITS between symbols
        for sym in sym_by_id.values():
            imported_files = file_imports_map.get(sym.file_path, set())
            for callee_name in sym.calls:
                if callee_name == sym.name:
                    continue
                candidates = sym_by_name.get(callee_name, [])
                if not candidates:
                    continue
                target = self._pick_best_symbol_target(sym.file_path, imported_files, candidates)
                if target is not None and target.node_id != sym.node_id:
                    g.add_edge(sym.node_id, target.node_id, relation="CALLS")

            for base_name in sym.bases:
                leaf_base = base_name.rsplit(".", 1)[-1].split("[", 1)[0].strip()
                candidates = [
                    c for c in sym_by_name.get(leaf_base, []) if c.kind in {"class", "struct", "interface", "trait"}
                ]
                if not candidates:
                    continue
                target = self._pick_best_symbol_target(sym.file_path, imported_files, candidates)
                if target is not None and target.node_id != sym.node_id:
                    g.add_edge(sym.node_id, target.node_id, relation="INHERITS")

        self.graph = g
        self._symbol_by_id = sym_by_id
        self._symbols_by_name = sym_by_name
        self._pagerank = self._compute_pagerank()

    @staticmethod
    def _pick_best_symbol_target(
        src_file: str,
        imported_files: set[str],
        candidates: list[SymbolRecord],
    ) -> SymbolRecord | None:
        if len(candidates) == 1:
            return candidates[0]
        # 1. Same file
        for c in candidates:
            if c.file_path == src_file:
                return c
        # 2. Directly imported file
        for c in candidates:
            if c.file_path in imported_files:
                return c
        # 3. Prefer non-test definition if unambiguous
        non_test = [c for c in candidates if "test" not in c.file_path.lower()]
        if len(non_test) == 1:
            return non_test[0]
        return candidates[0] if len(candidates) <= 3 else None

    def _compute_pagerank(self, personalization: dict[str, float] | None = None) -> dict[str, float]:
        if self.graph.number_of_nodes() == 0:
            return {}
        try:
            return nx.pagerank(self.graph, alpha=0.85, personalization=personalization, max_iter=100)
        except Exception:
            # Fallback to normalized degree centrality
            deg = dict(self.graph.degree())
            total = sum(deg.values()) or 1
            return {n: v / total for n, v in deg.items()}

    def ensure_indexed(self) -> None:
        if not self._indexed:
            self.index()

    def _top_ranked_symbols(self, *, limit: int = 15) -> list[SymbolRecord]:
        syms = list(self._symbol_by_id.values())
        syms.sort(key=lambda s: (-self._pagerank.get(s.node_id, 0.0), s.file_path, s.start_line))
        return syms[:limit]

    def repo_map(
        self,
        *,
        subpath: str = ".",
        max_files: int = 25,
        max_symbols_per_file: int = 12,
        focus_files: list[str] | None = None,
    ) -> dict[str, Any]:
        """Generate a PageRank-ranked repository skeleton map (Aider / CodeGraph style)."""
        self.ensure_indexed()
        prefix = subpath.strip().replace("\\", "/").strip("./")
        personalization: dict[str, float] | None = None
        if focus_files:
            p_map: dict[str, float] = {}
            for ff in focus_files:
                norm = ff.strip().replace("\\", "/").lstrip("./")
                fnode = f"file:{norm}"
                if fnode in self.graph:
                    p_map[fnode] = 10.0
                    for _, child in self.graph.out_edges(fnode):
                        p_map[child] = 5.0
            if p_map:
                personalization = p_map

        ranks = self._compute_pagerank(personalization=personalization) if personalization else self._pagerank

        file_scores: list[tuple[float, str, FileParseResult]] = []
        for rel, fres in self._file_cache.items():
            if prefix and not (rel == prefix or rel.startswith(f"{prefix}/")):
                continue
            f_score = ranks.get(f"file:{rel}", 0.0) + sum(
                ranks.get(s.node_id, 0.0) for s in fres.symbols
            )
            file_scores.append((f_score, rel, fres))

        file_scores.sort(key=lambda item: (-item[0], item[1]))
        selected = file_scores[: max(1, min(max_files, 100))]

        lines: list[str] = []
        files_payload: list[dict[str, Any]] = []
        for score, rel, fres in selected:
            ranked_syms = sorted(
                fres.symbols,
                key=lambda s: (-ranks.get(s.node_id, 0.0), s.start_line),
            )[: max(1, min(max_symbols_per_file, 40))]
            ranked_syms.sort(key=lambda s: s.start_line)
            lines.append(f"{rel} ({fres.language}, {fres.line_count} lines):")
            for s in ranked_syms:
                indent = "    " if s.parent_qualname else "  "
                lines.append(f"{indent}L{s.start_line}-L{s.end_line} [{s.kind}] {s.signature}")
            files_payload.append(
                {
                    "file": rel,
                    "language": fres.language,
                    "rank_score": round(score, 6),
                    "symbol_count": len(fres.symbols),
                }
            )

        return {
            "total_indexed_files": len(self._file_cache),
            "shown_files": len(selected),
            "files": files_payload,
            "repo_map": "\n".join(lines) if lines else "(No source files matched.)",
        }

    def find_symbol(
        self,
        query: str,
        *,
        kind: str = "",
        path_prefix: str = "",
        limit: int = 20,
    ) -> dict[str, Any]:
        """Search AST symbols by exact, prefix, or substring match ranked by PageRank."""
        self.ensure_indexed()
        q = query.strip().lower()
        if not q:
            raise ValueError("query cannot be empty.")
        kind_filter = kind.strip().lower()
        prefix = path_prefix.strip().replace("\\", "/").strip("./")

        scored: list[tuple[int, float, SymbolRecord]] = []
        for sym in self._symbol_by_id.values():
            if kind_filter and sym.kind.lower() != kind_filter:
                continue
            if prefix and not (sym.file_path == prefix or sym.file_path.startswith(f"{prefix}/")):
                continue
            lname = sym.name.lower()
            lqname = sym.qualname.lower()
            if lname == q or lqname == q:
                tier = 0
            elif lname.startswith(q) or lqname.startswith(q):
                tier = 1
            elif q in lqname:
                tier = 2
            else:
                continue
            scored.append((tier, -self._pagerank.get(sym.node_id, 0.0), sym))

        scored.sort(key=lambda item: (item[0], item[1], item[2].file_path, item[2].start_line))
        matches = []
        for _, _, sym in scored[: max(1, min(limit, 100))]:
            matches.append(
                {
                    "node_id": sym.node_id,
                    "name": sym.name,
                    "qualname": sym.qualname,
                    "kind": sym.kind,
                    "file": sym.file_path,
                    "start_line": sym.start_line,
                    "end_line": sym.end_line,
                    "signature": sym.signature,
                    "docstring": sym.docstring,
                    "complexity": sym.complexity,
                    "pagerank": round(self._pagerank.get(sym.node_id, 0.0), 6),
                }
            )
        return {"query": query, "match_count": len(matches), "matches": matches}

    def _resolve_node(self, identifier: str) -> str | None:
        raw = identifier.strip()
        if not raw:
            return None
        if raw in self.graph:
            return raw
        norm = raw.replace("\\", "/").lstrip("./")
        if f"file:{norm}" in self.graph:
            return f"file:{norm}"
        # Exact qualname or name match
        exact_q = [s for s in self._symbol_by_id.values() if s.qualname == raw]
        if exact_q:
            exact_q.sort(key=lambda s: -self._pagerank.get(s.node_id, 0.0))
            return exact_q[0].node_id
        exact_n = self._symbols_by_name.get(raw, [])
        if exact_n:
            ranked = sorted(exact_n, key=lambda s: -self._pagerank.get(s.node_id, 0.0))
            return ranked[0].node_id
        # Case-insensitive fallback
        low = raw.lower()
        for sym in self._symbol_by_id.values():
            if sym.qualname.lower() == low or sym.name.lower() == low:
                return sym.node_id
        return None

    def get_callers_callees(
        self,
        symbol: str,
        *,
        direction: str = "both",
        depth: int = 1,
        limit: int = 30,
    ) -> dict[str, Any]:
        """Return callers, callees, and inheritance relationships for a symbol."""
        self.ensure_indexed()
        node_id = self._resolve_node(symbol)
        if node_id is None:
            return {"found": False, "symbol": symbol, "error": f"Symbol or file not found: {symbol}"}

        max_d = max(1, min(depth, 4))
        dir_clean = direction.strip().lower()
        callers: list[dict[str, Any]] = []
        callees: list[dict[str, Any]] = []
        inherits: list[dict[str, Any]] = []
        subclasses: list[dict[str, Any]] = []

        def _fmt_node(nid: str, hop: int, rel_kind: str) -> dict[str, Any]:
            sym = self._symbol_by_id.get(nid)
            if sym is not None:
                return {
                    "qualname": sym.qualname,
                    "kind": sym.kind,
                    "file": sym.file_path,
                    "line": sym.start_line,
                    "relation": rel_kind,
                    "depth": hop,
                }
            return {"node": nid.removeprefix("file:"), "kind": "file", "relation": rel_kind, "depth": hop}

        if dir_clean in {"both", "callers", "in"}:
            visited: set[str] = {node_id}
            frontier = [node_id]
            for hop in range(1, max_d + 1):
                nxt: list[str] = []
                for cur in frontier:
                    for pred, _, edata in self.graph.in_edges(cur, data=True):
                        rel_kind = str(edata.get("relation", ""))
                        if rel_kind == "CALLS" and pred not in visited:
                            visited.add(pred)
                            callers.append(_fmt_node(pred, hop, rel_kind))
                            nxt.append(pred)
                        elif rel_kind == "INHERITS" and hop == 1:
                            subclasses.append(_fmt_node(pred, hop, "SUBCLASS_OF"))
                frontier = nxt

        if dir_clean in {"both", "callees", "out"}:
            visited_out: set[str] = {node_id}
            frontier = [node_id]
            for hop in range(1, max_d + 1):
                nxt = []
                for cur in frontier:
                    for _, succ, edata in self.graph.out_edges(cur, data=True):
                        rel_kind = str(edata.get("relation", ""))
                        if rel_kind == "CALLS" and succ not in visited_out:
                            visited_out.add(succ)
                            callees.append(_fmt_node(succ, hop, rel_kind))
                            nxt.append(succ)
                        elif rel_kind == "INHERITS" and hop == 1:
                            inherits.append(_fmt_node(succ, hop, "INHERITS"))
                frontier = nxt

        sym_obj = self._symbol_by_id.get(node_id)
        return {
            "found": True,
            "target": sym_obj.qualname if sym_obj else node_id.removeprefix("file:"),
            "file": sym_obj.file_path if sym_obj else node_id.removeprefix("file:"),
            "line": sym_obj.start_line if sym_obj else 1,
            "callers": callers[:limit],
            "callees": callees[:limit],
            "inherits": inherits[:limit],
            "subclasses": subclasses[:limit],
        }

    def impact_analysis(
        self,
        target: str,
        *,
        max_depth: int = 3,
        include_tests: bool = True,
    ) -> dict[str, Any]:
        """Compute transitive blast radius (impacted callers, files, and tests) for a symbol or file."""
        self.ensure_indexed()
        node_id = self._resolve_node(target)
        if node_id is None:
            return {"found": False, "target": target, "error": f"Symbol or file not found: {target}"}

        depth_cap = max(1, min(max_depth, 6))
        seed_nodes = [node_id]
        # If target is a file, include all symbols contained in that file as seeds
        if node_id.startswith("file:"):
            for _, child, edata in self.graph.out_edges(node_id, data=True):
                if edata.get("relation") == "CONTAINS":
                    seed_nodes.append(child)

        visited: dict[str, int] = {n: 0 for n in seed_nodes}
        frontier = list(seed_nodes)
        for hop in range(1, depth_cap + 1):
            nxt: list[str] = []
            for cur in frontier:
                for pred, _, edata in self.graph.in_edges(cur, data=True):
                    if edata.get("relation") in {"CALLS", "IMPORTS", "INHERITS"} and pred not in visited:
                        visited[pred] = hop
                        nxt.append(pred)
            frontier = nxt

        impacted_symbols: list[dict[str, Any]] = []
        impacted_files: set[str] = set()
        impacted_tests: set[str] = set()

        for nid, hop in sorted(visited.items(), key=lambda kv: (kv[1], kv[0])):
            if hop == 0:
                continue
            sym = self._symbol_by_id.get(nid)
            if sym is not None:
                is_test = "test" in sym.file_path.lower() or sym.name.lower().startswith("test_")
                if is_test and not include_tests:
                    continue
                impacted_symbols.append(
                    {
                        "qualname": sym.qualname,
                        "kind": sym.kind,
                        "file": sym.file_path,
                        "line": sym.start_line,
                        "depth": hop,
                    }
                )
                impacted_files.add(sym.file_path)
                if is_test:
                    impacted_tests.add(sym.file_path)
            elif nid.startswith("file:"):
                fpath = nid.removeprefix("file:")
                is_test = "test" in fpath.lower()
                if is_test and not include_tests:
                    continue
                impacted_files.add(fpath)
                if is_test:
                    impacted_tests.add(fpath)

        return {
            "found": True,
            "target": target,
            "resolved_node": node_id,
            "max_depth": depth_cap,
            "impacted_symbol_count": len(impacted_symbols),
            "impacted_file_count": len(impacted_files),
            "impacted_files": sorted(impacted_files)[:50],
            "impacted_tests": sorted(impacted_tests)[:30],
            "impacted_symbols": impacted_symbols[:50],
        }

    def file_outline(self, rel_path: str) -> dict[str, Any]:
        """Return AST symbol outline, imports, and file dependencies for a single file."""
        target = resolve_within_workspace(self.workspace, rel_path)
        if self.policy is not None:
            self.policy.assert_path_not_protected(target)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: {rel_path}")
        self.ensure_indexed()
        norm_rel = target.relative_to(self.workspace).as_posix()
        fres = self._file_cache.get(norm_rel)
        if fres is None:
            fres = self._parse_file(target, norm_rel)
            if fres is None:
                raise ValueError(f"Unsupported or binary file for AST outline: {norm_rel}")
            self._rebuild_graph()

        fnode = f"file:{norm_rel}"
        imported_by = sorted(
            u.removeprefix("file:")
            for u, _, d in self.graph.in_edges(fnode, data=True)
            if d.get("relation") == "IMPORTS" and u.startswith("file:")
        )
        imports_local = sorted(
            v.removeprefix("file:")
            for _, v, d in self.graph.out_edges(fnode, data=True)
            if d.get("relation") == "IMPORTS" and v.startswith("file:")
        )
        return {
            "file": norm_rel,
            "language": fres.language,
            "parser_backend": fres.parser_backend,
            "line_count": fres.line_count,
            "imports": fres.imports,
            "imports_local_files": imports_local,
            "imported_by_files": imported_by,
            "symbols": [
                {
                    "name": s.name,
                    "qualname": s.qualname,
                    "kind": s.kind,
                    "start_line": s.start_line,
                    "end_line": s.end_line,
                    "signature": s.signature,
                    "docstring": s.docstring,
                    "complexity": s.complexity,
                    "calls": s.calls[:15],
                    "bases": s.bases,
                }
                for s in fres.symbols
            ],
        }

    def dependency_path(self, source: str, target: str) -> dict[str, Any]:
        """Find the shortest directed dependency chain between two symbols or files."""
        self.ensure_indexed()
        src_node = self._resolve_node(source)
        dst_node = self._resolve_node(target)
        if src_node is None:
            return {"found": False, "error": f"Source not found in code graph: {source}"}
        if dst_node is None:
            return {"found": False, "error": f"Target not found in code graph: {target}"}
        try:
            path = nx.shortest_path(self.graph, source=src_node, target=dst_node)
        except nx.NetworkXNoPath:
            return {
                "found": False,
                "source": src_node,
                "target": dst_node,
                "message": "No directed dependency path exists between source and target.",
            }
        hops: list[dict[str, Any]] = []
        for idx, nid in enumerate(path):
            sym = self._symbol_by_id.get(nid)
            edge_rel = ""
            if idx + 1 < len(path):
                edge_rel = str(self.graph.edges[nid, path[idx + 1]].get("relation", ""))
            hops.append(
                {
                    "node": sym.qualname if sym else nid.removeprefix("file:"),
                    "kind": sym.kind if sym else "file",
                    "file": sym.file_path if sym else nid.removeprefix("file:"),
                    "line": sym.start_line if sym else 1,
                    "next_relation": edge_rel,
                }
            )
        return {"found": True, "length": len(path) - 1, "path": hops}


class CodeGraphToolkit:
    """Built-in CodeGraph tool wrapper with security redaction and LLM tool definitions."""

    def __init__(
        self,
        *,
        workspace: Path,
        policy: SecurityPolicy | None = None,
        vault: SecretVault | None = None,
    ) -> None:
        self.workspace = workspace.expanduser().resolve()
        self.policy = policy
        self.vault = vault
        self.engine = CodeGraphEngine(self.workspace, policy=policy)
        self.tool_names: frozenset[str] = CODEGRAPH_TOOLS

    def set_workspace(self, workspace: Path) -> None:
        self.workspace = workspace.expanduser().resolve()
        self.engine.set_workspace(self.workspace)

    def clear_caches(self) -> bool:
        return self.engine.clear_caches()

    def _sanitize_payload(self, obj: Any) -> Any:
        if isinstance(obj, str):
            text = self.vault.redact(obj) if self.vault is not None else obj
            return sanitize_terminal_text(text)
        if isinstance(obj, list):
            return [self._sanitize_payload(v) for v in obj]
        if isinstance(obj, dict):
            return {k: self._sanitize_payload(v) for k, v in obj.items()}
        return obj

    def get_tool_definitions(self) -> list[ToolDefinition]:
        return [
            ToolDefinition(
                name="codegraph_index",
                description=(
                    "Build or incrementally refresh the workspace AST & NetworkX CodeGraph "
                    "(tree-sitter multi-language parser + PageRank + circular import detection)."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Optional workspace-relative subdirectory to index (default: '.').",
                        },
                        "force_rebuild": {
                            "type": "boolean",
                            "description": "Force full re-parse ignoring incremental cache (default: false).",
                        },
                        "max_files": {
                            "type": "integer",
                            "description": "Maximum source files to index (default: 2500).",
                        },
                    },
                },
            ),
            ToolDefinition(
                name="codegraph_repo_map",
                description=(
                    "Generate a token-efficient, PageRank-ranked repository skeleton map showing "
                    "the most central files and AST symbol signatures."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Optional subdirectory filter."},
                        "max_files": {"type": "integer", "description": "Max files to include (default: 25)."},
                        "max_symbols_per_file": {
                            "type": "integer",
                            "description": "Max symbols per file (default: 12).",
                        },
                        "focus_files": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional workspace-relative files to boost via Personalized PageRank.",
                        },
                    },
                },
            ),
            ToolDefinition(
                name="codegraph_find_symbol",
                description=(
                    "Find functions, methods, classes, structs, interfaces, or traits across the "
                    "workspace AST graph ranked by PageRank centrality."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Symbol name or substring to search for."},
                        "kind": {
                            "type": "string",
                            "description": "Optional symbol kind filter (function, method, class, struct, interface, trait).",
                        },
                        "path": {"type": "string", "description": "Optional directory prefix filter."},
                        "limit": {"type": "integer", "description": "Max matches to return (default: 20)."},
                    },
                    "required": ["query"],
                },
            ),
            ToolDefinition(
                name="codegraph_get_callers_callees",
                description=(
                    "Traverse incoming callers, outgoing callees, and inheritance/subclass edges "
                    "for a symbol in the workspace CodeGraph."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "symbol": {"type": "string", "description": "Symbol name, qualname, or node_id."},
                        "direction": {
                            "type": "string",
                            "enum": ["both", "callers", "callees"],
                            "description": "Traversal direction (default: 'both').",
                        },
                        "depth": {"type": "integer", "description": "Traversal depth 1-4 (default: 1)."},
                        "limit": {"type": "integer", "description": "Max edges per category (default: 30)."},
                    },
                    "required": ["symbol"],
                },
            ),
            ToolDefinition(
                name="codegraph_impact_analysis",
                description=(
                    "Compute the transitive blast radius (impacted callers, dependent files, and "
                    "impacted test files) before editing a symbol or file."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "target": {
                            "type": "string",
                            "description": "Symbol name, qualname, or workspace-relative file path.",
                        },
                        "max_depth": {"type": "integer", "description": "Max transitive hops 1-6 (default: 3)."},
                        "include_tests": {
                            "type": "boolean",
                            "description": "Include impacted test files/symbols (default: true).",
                        },
                    },
                    "required": ["target"],
                },
            ),
            ToolDefinition(
                name="codegraph_file_outline",
                description=(
                    "Return the AST symbol outline, imports, local dependencies, and importers for a file."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Workspace-relative file path."},
                    },
                    "required": ["path"],
                },
            ),
            ToolDefinition(
                name="codegraph_dependency_path",
                description=(
                    "Find the shortest directed dependency chain (imports/calls/inheritance) "
                    "between two symbols or files in the workspace."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "source": {"type": "string", "description": "Source symbol or file path."},
                        "target": {"type": "string", "description": "Target symbol or file path."},
                    },
                    "required": ["source", "target"],
                },
            ),
        ]

    def execute(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        args = arguments or {}
        try:
            if name == "codegraph_index":
                res = self.engine.index(
                    subpath=str(args.get("path") or "."),
                    force_rebuild=bool(args.get("force_rebuild", False)),
                    max_files=max(1, min(int(args.get("max_files") or MAX_CODEGRAPH_FILES), MAX_CODEGRAPH_FILES)),
                )
            elif name == "codegraph_repo_map":
                focus = args.get("focus_files")
                res = self.engine.repo_map(
                    subpath=str(args.get("path") or "."),
                    max_files=int(args.get("max_files") or 25),
                    max_symbols_per_file=int(args.get("max_symbols_per_file") or 12),
                    focus_files=[str(x) for x in focus] if isinstance(focus, list) else None,
                )
            elif name == "codegraph_find_symbol":
                res = self.engine.find_symbol(
                    query=str(args.get("query") or ""),
                    kind=str(args.get("kind") or ""),
                    path_prefix=str(args.get("path") or ""),
                    limit=int(args.get("limit") or 20),
                )
            elif name == "codegraph_get_callers_callees":
                res = self.engine.get_callers_callees(
                    symbol=str(args.get("symbol") or ""),
                    direction=str(args.get("direction") or "both"),
                    depth=int(args.get("depth") or 1),
                    limit=int(args.get("limit") or 30),
                )
            elif name == "codegraph_impact_analysis":
                res = self.engine.impact_analysis(
                    target=str(args.get("target") or ""),
                    max_depth=int(args.get("max_depth") or 3),
                    include_tests=bool(args.get("include_tests", True)),
                )
            elif name == "codegraph_file_outline":
                res = self.engine.file_outline(str(args.get("path") or ""))
            elif name == "codegraph_dependency_path":
                res = self.engine.dependency_path(
                    source=str(args.get("source") or ""),
                    target=str(args.get("target") or ""),
                )
            else:
                raise KeyError(f"Unknown CodeGraph tool: {name}")
            return self._sanitize_payload(res)
        except (ValueError, FileNotFoundError, PathSecurityError, PermissionError, KeyError) as exc:
            return {"error": self._sanitize_payload(str(exc))}
