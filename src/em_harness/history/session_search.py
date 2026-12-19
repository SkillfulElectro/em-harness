"""Hermes-inspired FTS5 cross-session recall over EM Harness JSONL chat sessions (zero extra deps).

Uses Python stdlib `sqlite3` with FTS5 (and automatic LIKE fallback when SQLite lacks FTS5)
to incrementally index `~/.em-harness/sessions/*.jsonl` for fast BM25 cross-session search.
Strictly unavailable in `customization` mode to preserve Hard Context Isolation.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import sqlite3
from typing import Any

from em_harness.llm.base import ToolDefinition
from em_harness.security.sanitizer import sanitize_terminal_text
from em_harness.security.secrets import SecretVault

MAX_SNIPPET_CHARS = 480
MAX_READ_MSG_CHARS = 1200

SESSION_SEARCH_TOOL_DEFINITION = ToolDefinition(
    name="session_search",
    description=(
        "Search or recall past EM Harness conversations across sessions using SQLite FTS5 BM25 ranking. "
        "Pass `query` to discover matching sessions, `session_id` + `query` to search inside one session, "
        "`session_id` alone to read a bounded preview, or no arguments to browse recent sessions."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Keywords or phrase to search across past session transcripts",
            },
            "session_id": {
                "type": "string",
                "description": "Optional specific session ID to inspect or search within",
            },
            "limit": {
                "type": "integer",
                "description": "Maximum results to return (1-20, default 5)",
            },
        },
        "required": [],
    },
)


def _fts_query_expr(raw: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9_.-]+", raw)
    if not tokens:
        return ""
    return " ".join(f'"{t}"' for t in tokens[:12])


class SessionSearchIndex:
    """Incremental SQLite FTS5 index over `~/.em-harness/sessions/*.jsonl`."""

    def __init__(self, harness_home: Path, *, vault: SecretVault | None = None) -> None:
        self.harness_home = harness_home.expanduser().resolve()
        self.sessions_dir = self.harness_home / "sessions"
        self.db_path = self.sessions_dir / "search_index.sqlite3"
        self.vault = vault
        self._fts5_supported: bool | None = None

    def _clean(self, text: str, max_chars: int = MAX_SNIPPET_CHARS) -> str:
        if self.vault is not None:
            text = self.vault.redact(text)
        text = sanitize_terminal_text(text)
        if len(text) > max_chars:
            text = text[: max_chars - 3] + "..."
        return text

    def _connect(self) -> sqlite3.Connection:
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS indexed_files (
                session_id TEXT PRIMARY KEY,
                title TEXT NOT NULL DEFAULT '',
                mode TEXT NOT NULL DEFAULT '',
                mtime_ns INTEGER NOT NULL,
                size_bytes INTEGER NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS session_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                msg_index INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_session_messages_sid ON session_messages(session_id)"
        )
        if self._fts5_supported is None:
            try:
                conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS session_messages_fts
                    USING fts5(session_id UNINDEXED, role UNINDEXED, content, tokenize='porter unicode61')
                    """
                )
                self._fts5_supported = True
            except sqlite3.OperationalError:
                self._fts5_supported = False
        return conn

    def _load_index_meta(self) -> dict[str, dict[str, Any]]:
        idx_file = self.sessions_dir / "index.json"
        if not idx_file.is_file():
            return {}
        try:
            raw = json.loads(idx_file.read_text(encoding="utf-8"))
        except Exception:
            return {}
        sessions = raw.get("sessions") if isinstance(raw, dict) else raw
        if not isinstance(sessions, list):
            return {}
        out: dict[str, dict[str, Any]] = {}
        for item in sessions:
            if isinstance(item, dict) and item.get("session_id"):
                out[str(item["session_id"])] = item
        return out

    def sync(self) -> int:
        """Incrementally index new or updated JSONL session files. Returns count of reindexed files."""
        if not self.sessions_dir.is_dir():
            return 0
        meta_map = self._load_index_meta()
        conn = self._connect()
        reindexed = 0
        try:
            existing: dict[str, tuple[int, int]] = {
                row["session_id"]: (int(row["mtime_ns"]), int(row["size_bytes"]))
                for row in conn.execute("SELECT session_id, mtime_ns, size_bytes FROM indexed_files")
            }
            seen: set[str] = set()
            for path in sorted(self.sessions_dir.glob("*.jsonl")):
                sid = path.stem
                seen.add(sid)
                try:
                    st = path.stat()
                except OSError:
                    continue
                sig = (st.st_mtime_ns, st.st_size)
                if existing.get(sid) == sig:
                    continue
                meta = meta_map.get(sid, {})
                title = str(meta.get("title") or sid)
                mode = str(meta.get("mode") or "")
                conn.execute("DELETE FROM session_messages WHERE session_id = ?", (sid,))
                if self._fts5_supported:
                    conn.execute("DELETE FROM session_messages_fts WHERE session_id = ?", (sid,))
                msg_idx = 0
                try:
                    with path.open("r", encoding="utf-8", errors="replace") as fh:
                        for line in fh:
                            stripped = line.strip()
                            if not stripped:
                                continue
                            try:
                                obj = json.loads(stripped)
                            except json.JSONDecodeError:
                                continue
                            if not isinstance(obj, dict):
                                continue
                            role = str(obj.get("role") or "unknown")
                            content = str(obj.get("content") or "").strip()
                            if not content:
                                continue
                            safe_content = self._clean(content, max_chars=8000)
                            conn.execute(
                                "INSERT INTO session_messages(session_id, msg_index, role, content) VALUES (?, ?, ?, ?)",
                                (sid, msg_idx, role, safe_content),
                            )
                            if self._fts5_supported:
                                conn.execute(
                                    "INSERT INTO session_messages_fts(session_id, role, content) VALUES (?, ?, ?)",
                                    (sid, role, safe_content),
                                )
                            msg_idx += 1
                except OSError:
                    continue
                conn.execute(
                    """
                    INSERT OR REPLACE INTO indexed_files(session_id, title, mode, mtime_ns, size_bytes)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (sid, self._clean(title, 200), mode, sig[0], sig[1]),
                )
                reindexed += 1

            # Prune deleted sessions
            stale = set(existing) - seen
            for sid in stale:
                conn.execute("DELETE FROM session_messages WHERE session_id = ?", (sid,))
                if self._fts5_supported:
                    conn.execute("DELETE FROM session_messages_fts WHERE session_id = ?", (sid,))
                conn.execute("DELETE FROM indexed_files WHERE session_id = ?", (sid,))
            conn.commit()
        finally:
            conn.close()
        return reindexed

    def search(
        self,
        *,
        query: str = "",
        session_id: str = "",
        limit: int = 5,
    ) -> dict[str, Any]:
        """Execute discovery, in-session search, bounded read, or recent browse."""
        self.sync()
        capped_limit = max(1, min(20, int(limit or 5)))
        q = (query or "").strip()
        sid = (session_id or "").strip()

        conn = self._connect()
        try:
            if not q and not sid:
                rows = conn.execute(
                    """
                    SELECT session_id, title, mode, size_bytes
                    FROM indexed_files
                    ORDER BY mtime_ns DESC
                    LIMIT ?
                    """,
                    (capped_limit,),
                ).fetchall()
                return {
                    "success": True,
                    "mode": "browse",
                    "fts5_enabled": bool(self._fts5_supported),
                    "sessions": [dict(r) for r in rows],
                }

            if sid and not q:
                meta_row = conn.execute(
                    "SELECT session_id, title, mode FROM indexed_files WHERE session_id = ?",
                    (sid,),
                ).fetchone()
                if meta_row is None:
                    return {"success": False, "error": f"Session '{sid}' not found in index."}
                rows = conn.execute(
                    """
                    SELECT msg_index, role, content
                    FROM session_messages
                    WHERE session_id = ?
                    ORDER BY msg_index ASC
                    LIMIT ?
                    """,
                    (sid, capped_limit * 2),
                ).fetchall()
                return {
                    "success": True,
                    "mode": "read",
                    "session_id": sid,
                    "title": meta_row["title"],
                    "session_mode": meta_row["mode"],
                    "messages": [
                        {
                            "index": int(r["msg_index"]),
                            "role": str(r["role"]),
                            "content": self._clean(str(r["content"]), MAX_READ_MSG_CHARS),
                        }
                        for r in rows
                    ],
                }

            # FTS5 or LIKE fallback search
            results: list[dict[str, Any]] = []
            seen_sessions: set[str] = set()
            fts_expr = _fts_query_expr(q)
            if self._fts5_supported and fts_expr:
                if sid:
                    sql = """
                        SELECT f.session_id, f.role, snippet(session_messages_fts, 2, '[', ']', '...', 24) AS snip,
                               bm25(session_messages_fts) AS rank, i.title, i.mode
                        FROM session_messages_fts f
                        JOIN indexed_files i ON i.session_id = f.session_id
                        WHERE session_messages_fts MATCH ? AND f.session_id = ?
                        ORDER BY rank ASC
                        LIMIT ?
                    """
                    rows = conn.execute(sql, (fts_expr, sid, capped_limit)).fetchall()
                else:
                    sql = """
                        SELECT f.session_id, f.role, snippet(session_messages_fts, 2, '[', ']', '...', 24) AS snip,
                               bm25(session_messages_fts) AS rank, i.title, i.mode
                        FROM session_messages_fts f
                        JOIN indexed_files i ON i.session_id = f.session_id
                        WHERE session_messages_fts MATCH ?
                        ORDER BY rank ASC
                        LIMIT ?
                    """
                    rows = conn.execute(sql, (fts_expr, capped_limit * 4)).fetchall()

                for r in rows:
                    row_sid = str(r["session_id"])
                    if not sid:
                        if row_sid in seen_sessions:
                            continue
                        seen_sessions.add(row_sid)
                    results.append(
                        {
                            "session_id": row_sid,
                            "title": str(r["title"]),
                            "session_mode": str(r["mode"]),
                            "role": str(r["role"]),
                            "snippet": self._clean(str(r["snip"]), MAX_SNIPPET_CHARS),
                        }
                    )
                    if len(results) >= capped_limit:
                        break
            else:
                like_pat = f"%{q}%"
                if sid:
                    rows = conn.execute(
                        """
                        SELECT m.session_id, m.role, m.content, i.title, i.mode
                        FROM session_messages m
                        JOIN indexed_files i ON i.session_id = m.session_id
                        WHERE m.session_id = ? AND m.content LIKE ?
                        ORDER BY m.msg_index DESC
                        LIMIT ?
                        """,
                        (sid, like_pat, capped_limit),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT m.session_id, m.role, m.content, i.title, i.mode
                        FROM session_messages m
                        JOIN indexed_files i ON i.session_id = m.session_id
                        WHERE m.content LIKE ?
                        ORDER BY i.mtime_ns DESC
                        LIMIT ?
                        """,
                        (like_pat, capped_limit * 4),
                    ).fetchall()
                for r in rows:
                    row_sid = str(r["session_id"])
                    if not sid:
                        if row_sid in seen_sessions:
                            continue
                        seen_sessions.add(row_sid)
                    results.append(
                        {
                            "session_id": row_sid,
                            "title": str(r["title"]),
                            "session_mode": str(r["mode"]),
                            "role": str(r["role"]),
                            "snippet": self._clean(str(r["content"]), MAX_SNIPPET_CHARS),
                        }
                    )
                    if len(results) >= capped_limit:
                        break

            return {
                "success": True,
                "mode": "search_in_session" if sid else "discover",
                "query": q,
                "fts5_enabled": bool(self._fts5_supported),
                "count": len(results),
                "results": results,
            }
        finally:
            conn.close()
