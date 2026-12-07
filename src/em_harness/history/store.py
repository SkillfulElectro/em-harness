"""Lightweight, disk-backed JSONL chat history store.

Design goals for minimal memory footprint:
  - Listing sessions reads ONLY the tiny `index.json` metadata file (never loads transcripts).
  - Appending a turn is an O(1) append to `<session_id>.jsonl`.
  - Loading a session streams only that session's JSONL lines on demand.
  - `customization` mode NEVER reads or writes chat history (Hard Context Isolation).
"""

from __future__ import annotations

import json
import os
import tempfile
import re
import secrets
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from em_harness.llm.base import Message, ToolCall

SESSION_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{4,64}$")


@dataclass(slots=True)
class ChatSessionMeta:
    session_id: str
    title: str
    mode: str
    created_at: str
    updated_at: str
    message_count: int = 0


def _utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def _serialize_message(msg: Message) -> dict[str, Any]:
    data: dict[str, Any] = {
        "role": msg.role,
        "content": msg.content,
    }
    if msg.thinking:
        data["thinking"] = msg.thinking
    if msg.tool_calls:
        data["tool_calls"] = [
            {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
            for tc in msg.tool_calls
        ]
    if msg.tool_call_id is not None:
        data["tool_call_id"] = msg.tool_call_id
    if msg.tool_name is not None:
        data["tool_name"] = msg.tool_name
    if msg.stats:
        data["stats"] = dict(msg.stats)
    return data


def _deserialize_message(raw: dict[str, Any]) -> Message:
    calls = [
        ToolCall(
            id=str(tc.get("id", "call_0")),
            name=str(tc.get("name", "")),
            arguments=dict(tc.get("arguments") or {}),
        )
        for tc in (raw.get("tool_calls") or [])
        if isinstance(tc, dict)
    ]
    role = raw.get("role", "user")
    if role not in ("user", "assistant", "tool"):
        role = "user"
    raw_stats = raw.get("stats")
    return Message(
        role=role,
        content=str(raw.get("content", "")),
        thinking=str(raw.get("thinking", "")),
        tool_calls=calls,
        tool_call_id=raw.get("tool_call_id"),
        tool_name=raw.get("tool_name"),
        stats=dict(raw_stats) if isinstance(raw_stats, dict) else {},
    )


class ChatHistoryStore:
    """Stores persistent chat sessions under ~/.em-harness/sessions/ using JSONL."""

    def __init__(self, harness_home: Path) -> None:
        self.sessions_dir = (harness_home.expanduser().resolve() / "sessions")
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self.sessions_dir / "index.json"

    def _validate_id(self, session_id: str) -> str:
        cleaned = session_id.strip()
        if not SESSION_ID_RE.fullmatch(cleaned):
            raise ValueError(f"Invalid session ID: {session_id!r}")
        return cleaned

    def _session_file(self, session_id: str) -> Path:
        safe_id = self._validate_id(session_id)
        return self.sessions_dir / f"{safe_id}.jsonl"

    def _load_index(self) -> dict[str, ChatSessionMeta]:
        if not self._index_path.exists():
            return {}
        try:
            raw = json.loads(self._index_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
        out: dict[str, ChatSessionMeta] = {}
        if isinstance(raw, list):
            for item in raw:
                if isinstance(item, dict) and item.get("session_id"):
                    try:
                        meta = ChatSessionMeta(
                            session_id=str(item["session_id"]),
                            title=str(item.get("title", "Untitled chat")),
                            mode=str(item.get("mode", "base")),
                            created_at=str(item.get("created_at", "")),
                            updated_at=str(item.get("updated_at", "")),
                            message_count=int(item.get("message_count", 0)),
                        )
                        out[meta.session_id] = meta
                    except Exception:
                        continue
        return out

    @staticmethod
    def _atomic_write_text(path: Path, content: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(content)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    def _save_index(self, entries: dict[str, ChatSessionMeta]) -> None:
        ordered = sorted(entries.values(), key=lambda m: m.updated_at, reverse=True)
        payload = [asdict(m) for m in ordered]
        self._atomic_write_text(self._index_path, json.dumps(payload, indent=2) + "\n")

    def _rebuild_index_from_files(self) -> dict[str, ChatSessionMeta]:
        recovered: dict[str, ChatSessionMeta] = {}
        for jsonl_path in sorted(self.sessions_dir.glob("*.jsonl")):
            sid = jsonl_path.stem
            if not SESSION_ID_RE.fullmatch(sid):
                continue
            try:
                msgs = self.load_messages(sid)
            except Exception:
                continue
            stat = jsonl_path.stat()
            ts = datetime.fromtimestamp(stat.st_mtime, tz=UTC).isoformat()
            title = "Recovered chat"
            for m in msgs:
                if m.role == "user" and m.content.strip():
                    first_line = m.content.strip().splitlines()[0]
                    title = first_line[:64] + ("..." if len(first_line) > 64 else "")
                    break
            recovered[sid] = ChatSessionMeta(
                session_id=sid,
                title=title,
                mode="base",
                created_at=ts,
                updated_at=ts,
                message_count=len(msgs),
            )
        if recovered:
            self._save_index(recovered)
        return recovered

    def create_session(self, *, mode: str = "base", title: str = "New chat") -> ChatSessionMeta:
        if mode.strip().lower() == "customization":
            raise PermissionError(
                "Chat history persistence is disabled in customization mode for context isolation."
            )
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        session_id = f"chat-{stamp}-{secrets.token_hex(3)}"
        now = _utc_now_iso()
        meta = ChatSessionMeta(
            session_id=session_id,
            title=title.strip()[:80] or "New chat",
            mode=mode,
            created_at=now,
            updated_at=now,
            message_count=0,
        )
        self._session_file(session_id).touch(exist_ok=True)
        index = self._load_index()
        index[session_id] = meta
        self._save_index(index)
        return meta

    def list_sessions(self, limit: int = 50) -> list[ChatSessionMeta]:
        """Return session metadata sorted newest-first without loading transcripts into RAM."""
        index = self._load_index()
        if not index and any(self.sessions_dir.glob("*.jsonl")):
            index = self._rebuild_index_from_files()
        ordered = sorted(index.values(), key=lambda m: m.updated_at, reverse=True)
        return ordered[: max(1, limit)]

    def get_session_meta(self, session_id: str) -> ChatSessionMeta | None:
        """Return metadata for a single session without reading its JSONL transcript."""
        session_id = self._validate_id(session_id)
        index = self._load_index()
        if not index and any(self.sessions_dir.glob("*.jsonl")):
            index = self._rebuild_index_from_files()
        return index.get(session_id)

    def update_session_title(self, session_id: str, title: str) -> ChatSessionMeta | None:
        """Persist a descriptive chat title for an existing session."""
        session_id = self._validate_id(session_id)
        cleaned = " ".join(title.strip().splitlines()).strip()
        cleaned = " ".join(cleaned.split())[:80]
        if not cleaned:
            return None
        index = self._load_index()
        meta = index.get(session_id)
        if meta is None:
            return None
        meta.title = cleaned
        meta.updated_at = _utc_now_iso()
        index[session_id] = meta
        self._save_index(index)
        return meta

    def append_message(
        self,
        session_id: str,
        message: Message,
        *,
        mode: str | None = None,
    ) -> ChatSessionMeta:
        if mode and mode.strip().lower() == "customization":
            raise PermissionError("Cannot persist messages from customization mode.")
        path = self._session_file(session_id)
        line = json.dumps(_serialize_message(message), ensure_ascii=False)
        needs_leading_newline = False
        if path.exists() and path.stat().st_size > 0:
            with path.open("rb") as rfh:
                rfh.seek(-1, os.SEEK_END)
                needs_leading_newline = rfh.read(1) != b"\n"
        with path.open("a", encoding="utf-8") as fh:
            if needs_leading_newline:
                fh.write("\n")
            fh.write(line + "\n")
            fh.flush()

        index = self._load_index()
        now = _utc_now_iso()
        meta = index.get(session_id)
        if meta is None:
            meta = ChatSessionMeta(
                session_id=session_id,
                title="Restored chat",
                mode=mode or "base",
                created_at=now,
                updated_at=now,
                message_count=0,
            )
        meta.message_count += 1
        meta.updated_at = now
        if mode:
            meta.mode = mode
        if meta.title in ("New chat", "Untitled chat") and message.role == "user" and message.content.strip():
            first_line = message.content.strip().splitlines()[0]
            meta.title = first_line[:64] + ("..." if len(first_line) > 64 else "")
        index[session_id] = meta
        self._save_index(index)
        return meta

    def rewrite_session(
        self,
        session_id: str,
        messages: list[Message],
        *,
        mode: str | None = None,
    ) -> ChatSessionMeta:
        """Rewrite a session file cleanly (e.g., after context compaction)."""
        if mode and mode.strip().lower() == "customization":
            raise PermissionError("Cannot persist messages from customization mode.")
        path = self._session_file(session_id)
        serialized = "".join(
            json.dumps(_serialize_message(msg), ensure_ascii=False) + "\n"
            for msg in messages
        )
        self._atomic_write_text(path, serialized)
        index = self._load_index()
        now = _utc_now_iso()
        meta = index.get(session_id) or ChatSessionMeta(
            session_id=session_id,
            title="Compacted chat",
            mode=mode or "base",
            created_at=now,
            updated_at=now,
            message_count=0,
        )
        meta.message_count = len(messages)
        meta.updated_at = now
        if mode:
            meta.mode = mode
        index[session_id] = meta
        self._save_index(index)
        return meta

    def load_messages(self, session_id: str, *, max_messages: int | None = None) -> list[Message]:
        """Stream messages from disk for a single session; optionally bound to the last N turns."""
        path = self._session_file(session_id)
        if not path.exists():
            raise FileNotFoundError(f"Chat session {session_id!r} not found.")
        messages: list[Message] = []
        with path.open("r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    parsed = json.loads(line)
                    if isinstance(parsed, dict):
                        messages.append(_deserialize_message(parsed))
                except (json.JSONDecodeError, TypeError, ValueError, KeyError, AttributeError):
                    continue
        if max_messages is not None and max_messages > 0 and len(messages) > max_messages:
            return messages[-max_messages:]
        return messages

    def delete_session(self, session_id: str) -> bool:
        path = self._session_file(session_id)
        removed = False
        if path.exists():
            path.unlink()
            removed = True
        index = self._load_index()
        if session_id in index:
            del index[session_id]
            self._save_index(index)
            removed = True
        return removed
