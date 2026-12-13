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

from em_harness.llm.base import FileAttachment, Message, ToolCall

SESSION_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{4,64}$")


@dataclass(slots=True)
class ChatSessionMeta:
    session_id: str
    title: str
    mode: str
    created_at: str
    updated_at: str
    message_count: int = 0
    workspace_backend: str = "host"
    workspace_image: str = ""
    workspace_id: str = ""
    workspace_path: str = ""
    provider_profile_id: str = ""
    provider: str = ""
    model: str = ""
    approval_policy: str = ""
    thinking_enabled: bool | None = None
    reasoning_effort: str = ""
    streaming: bool | None = None

    @property
    def has_virtual_workspace(self) -> bool:
        return self.workspace_backend == "oci" and bool(self.workspace_image.strip())


def _utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def _serialize_message(msg: Message) -> dict[str, Any]:
    data: dict[str, Any] = {
        "role": msg.role,
        "content": msg.content,
    }
    if msg.id:
        data["id"] = msg.id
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
    if msg.attachments:
        # Preserve file references & bounded extracted text only; never bloat JSONL with base64
        data["attachments"] = [
            {
                "id": att.id,
                "name": att.name,
                "path": att.path,
                "media_type": att.media_type,
                "category": att.category,
                "size_bytes": att.size_bytes,
                "extracted_text": att.extracted_text,
                "truncated": att.truncated,
                "page_count": att.page_count,
            }
            for att in msg.attachments
        ]
    if msg.edited:
        data["edited"] = True
    if msg.edited_at:
        data["edited_at"] = msg.edited_at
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
    attachments: list[FileAttachment] = []
    valid_categories = {"image", "pdf", "text", "document", "spreadsheet", "presentation"}
    for att in raw.get("attachments") or []:
        if not isinstance(att, dict):
            continue
        cat = str(att.get("category", "text"))
        if cat not in valid_categories:
            cat = "text"
        attachments.append(
            FileAttachment(
                id=str(att.get("id", "att_0")),
                name=str(att.get("name", "")),
                path=str(att.get("path", "")),
                media_type=str(att.get("media_type", "application/octet-stream")),
                category=cat,  # type: ignore[arg-type]
                size_bytes=int(att.get("size_bytes", 0) or 0),
                extracted_text=str(att.get("extracted_text", "")),
                truncated=bool(att.get("truncated", False)),
                page_count=int(att["page_count"]) if isinstance(att.get("page_count"), int) else None,
            )
        )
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
        id=str(raw.get("id", "")),
        attachments=attachments,
        edited=bool(raw.get("edited", False)),
        edited_at=str(raw["edited_at"]) if raw.get("edited_at") else None,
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
                        raw_thinking = item.get("thinking_enabled")
                        raw_streaming = item.get("streaming")
                        meta = ChatSessionMeta(
                            session_id=str(item["session_id"]),
                            title=str(item.get("title", "Untitled chat")),
                            mode=str(item.get("mode", "base")),
                            created_at=str(item.get("created_at", "")),
                            updated_at=str(item.get("updated_at", "")),
                            message_count=int(item.get("message_count", 0)),
                            workspace_backend=str(item.get("workspace_backend", "host") or "host"),
                            workspace_image=str(item.get("workspace_image", "") or ""),
                            workspace_id=str(item.get("workspace_id", "") or ""),
                            workspace_path=str(item.get("workspace_path", "") or ""),
                            provider_profile_id=str(item.get("provider_profile_id", "") or ""),
                            provider=str(item.get("provider", "") or ""),
                            model=str(item.get("model", "") or ""),
                            approval_policy=str(item.get("approval_policy", "") or ""),
                            thinking_enabled=bool(raw_thinking) if isinstance(raw_thinking, bool) else None,
                            reasoning_effort=str(item.get("reasoning_effort", "") or ""),
                            streaming=bool(raw_streaming) if isinstance(raw_streaming, bool) else None,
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

    def create_session(
        self,
        *,
        mode: str = "base",
        title: str = "New chat",
        workspace_backend: str = "host",
        workspace_image: str = "",
        workspace_id: str = "",
        workspace_path: str = "",
        provider_profile_id: str = "",
        provider: str = "",
        model: str = "",
        approval_policy: str = "",
        thinking_enabled: bool | None = None,
        reasoning_effort: str = "",
        streaming: bool | None = None,
    ) -> ChatSessionMeta:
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
            workspace_backend=workspace_backend or "host",
            workspace_image=workspace_image or "",
            workspace_id=workspace_id or "",
            workspace_path=workspace_path or "",
            provider_profile_id=provider_profile_id.strip(),
            provider=provider.strip(),
            model=model.strip(),
            approval_policy=approval_policy.strip(),
            thinking_enabled=thinking_enabled,
            reasoning_effort=reasoning_effort.strip(),
            streaming=streaming,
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

    def list_virtual_workspace_sessions(
        self,
        *,
        exclude_session_id: str | None = None,
        limit: int = 100,
    ) -> list[ChatSessionMeta]:
        """Return saved chat sessions that have an attached virtual OCI workspace."""
        sessions = self.list_sessions(limit=max(1, limit))
        out: list[ChatSessionMeta] = []
        for meta in sessions:
            if not meta.has_virtual_workspace:
                continue
            if exclude_session_id and meta.session_id == exclude_session_id:
                continue
            out.append(meta)
        return out

    def find_virtual_workspace_session(self, identifier: str) -> ChatSessionMeta | None:
        """Find a virtual-workspace chat session by session_id, workspace_id, or title."""
        needle = identifier.strip()
        if not needle:
            return None
        sessions = self.list_virtual_workspace_sessions(limit=200)
        for meta in sessions:
            if meta.session_id == needle:
                return meta
        for meta in sessions:
            if (meta.workspace_id or meta.session_id) == needle:
                return meta
        lowered = needle.lower()
        title_matches = [m for m in sessions if m.title.strip().lower() == lowered]
        if len(title_matches) == 1:
            return title_matches[0]
        return None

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

    def update_session_workspace(
        self,
        session_id: str,
        *,
        workspace_backend: str = "host",
        workspace_image: str = "",
        workspace_id: str = "",
        workspace_path: str = "",
    ) -> ChatSessionMeta | None:
        """Persist virtual/host workspace binding for a chat session so it can be restored and exported."""
        session_id = self._validate_id(session_id)
        index = self._load_index()
        meta = index.get(session_id)
        if meta is None:
            return None
        meta.workspace_backend = "oci" if workspace_backend == "oci" else "host"
        meta.workspace_image = workspace_image.strip()
        meta.workspace_id = workspace_id.strip()
        meta.workspace_path = workspace_path.strip()
        meta.updated_at = _utc_now_iso()
        index[session_id] = meta
        self._save_index(index)
        return meta

    def update_session_state(
        self,
        session_id: str,
        *,
        mode: str | None = None,
        workspace_backend: str | None = None,
        workspace_image: str | None = None,
        workspace_id: str | None = None,
        workspace_path: str | None = None,
        provider_profile_id: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        approval_policy: str | None = None,
        thinking_enabled: bool | None = None,
        reasoning_effort: str | None = None,
        streaming: bool | None = None,
    ) -> ChatSessionMeta | None:
        """Persist per-chat mode, workspace, provider/model, and runtime settings."""
        if mode is not None and mode.strip().lower() == "customization":
            return None
        session_id = self._validate_id(session_id)
        index = self._load_index()
        meta = index.get(session_id)
        if meta is None:
            return None
        if mode is not None and mode.strip():
            meta.mode = mode.strip()
        if workspace_backend is not None:
            meta.workspace_backend = "oci" if workspace_backend == "oci" else "host"
        if workspace_image is not None:
            meta.workspace_image = workspace_image.strip()
        if workspace_id is not None:
            meta.workspace_id = workspace_id.strip()
        if workspace_path is not None:
            meta.workspace_path = workspace_path.strip()
        if provider_profile_id is not None:
            meta.provider_profile_id = provider_profile_id.strip()
        if provider is not None:
            meta.provider = provider.strip()
        if model is not None:
            meta.model = model.strip()
        if approval_policy is not None:
            meta.approval_policy = approval_policy.strip()
        if thinking_enabled is not None:
            meta.thinking_enabled = bool(thinking_enabled)
        if reasoning_effort is not None:
            meta.reasoning_effort = reasoning_effort.strip()
        if streaming is not None:
            meta.streaming = bool(streaming)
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
