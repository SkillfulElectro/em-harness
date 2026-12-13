"""First-class workspace file attachments and multimodal payload hydration.

Security & resource guarantees:
  - Every attached path is resolved strictly inside `${workspace}` via ``resolve_within_workspace``
    and verified against ``SecurityPolicy`` so path traversal, symlink escapes, and access to
    harness internals/vault are always blocked.
  - Enforces strict file-size limits per category and bounds extracted text so large files
    never silently blow out the context window.
  - Images and inline PDFs are hydrated lazily to base64 at request-build time; base64 blobs
    are never written into chat history JSONL files.
"""

from __future__ import annotations

import base64
import csv
import io
import json
from pathlib import Path
import secrets
from typing import TYPE_CHECKING, Iterable

if TYPE_CHECKING:
    from em_harness.llm.base import AttachmentCategory, FileAttachment, Message
from em_harness.security.paths import resolve_within_workspace
from em_harness.security.policy import SecurityPolicy
from em_harness.security.sanitizer import sanitize_terminal_text
from em_harness.security.secrets import SecretVault

MAX_IMAGE_ATTACHMENT_BYTES = 10 * 1024 * 1024  # 10 MiB
MAX_DOCUMENT_ATTACHMENT_BYTES = 20 * 1024 * 1024  # 20 MiB
MAX_INLINE_PDF_BYTES = 5 * 1024 * 1024  # 5 MiB native inline PDF cap
MAX_EXTRACTED_ATTACHMENT_CHARS = 16_000

IMAGE_EXTENSIONS: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}

TEXT_EXTENSIONS: dict[str, str] = {
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".csv": "text/csv",
    ".json": "application/json",
    ".py": "text/x-python",
    ".js": "text/javascript",
    ".ts": "text/typescript",
    ".tsx": "text/typescript",
    ".jsx": "text/javascript",
    ".yaml": "application/yaml",
    ".yml": "application/yaml",
    ".toml": "application/toml",
    ".xml": "application/xml",
    ".html": "text/html",
    ".htm": "text/html",
    ".css": "text/css",
    ".sql": "text/x-sql",
    ".sh": "text/x-shellscript",
    ".bash": "text/x-shellscript",
    ".rs": "text/x-rust",
    ".go": "text/x-go",
    ".java": "text/x-java",
    ".c": "text/x-c",
    ".h": "text/x-c",
    ".cpp": "text/x-c++",
    ".hpp": "text/x-c++",
    ".rb": "text/x-ruby",
    ".php": "text/x-php",
    ".ini": "text/plain",
    ".cfg": "text/plain",
    ".log": "text/plain",
    ".env.example": "text/plain",
}

OFFICE_EXTENSIONS: dict[str, tuple[str, AttachmentCategory]] = {
    ".pdf": ("application/pdf", "pdf"),
    ".docx": (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "document",
    ),
    ".pptx": (
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        "presentation",
    ),
    ".xlsx": (
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "spreadsheet",
    ),
}

SUPPORTED_ATTACHMENT_EXTENSIONS: frozenset[str] = frozenset(
    {
        *IMAGE_EXTENSIONS.keys(),
        *TEXT_EXTENSIONS.keys(),
        *OFFICE_EXTENSIONS.keys(),
    }
)


def is_supported_attachment_path(path: Path) -> bool:
    """Return True if *path* has a supported attachment extension or compound suffix."""
    if path.suffix.lower() in SUPPORTED_ATTACHMENT_EXTENSIONS:
        return True
    lower_name = path.name.lower()
    return any(
        lower_name.endswith(ext)
        for ext in SUPPORTED_ATTACHMENT_EXTENSIONS
        if ext.count(".") > 1
    )


class AttachmentError(ValueError):
    """Base error for invalid, oversized, or unsupported file attachments."""


class UnsupportedAttachmentError(AttachmentError):
    """Raised when a file extension/format is not supported for direct attachment."""


class AttachmentTooLargeError(AttachmentError):
    """Raised when an attached file exceeds configured byte limits."""


def classify_attachment(path: Path) -> tuple[str, AttachmentCategory]:
    """Return ``(media_type, category)`` for a supported file path, or raise UnsupportedAttachmentError."""
    ext = path.suffix.lower()
    if ext in IMAGE_EXTENSIONS:
        return IMAGE_EXTENSIONS[ext], "image"
    if ext in OFFICE_EXTENSIONS:
        return OFFICE_EXTENSIONS[ext]
    if ext in TEXT_EXTENSIONS:
        return TEXT_EXTENSIONS[ext], "text"
    lower_name = path.name.lower()
    for compound_ext, mime in TEXT_EXTENSIONS.items():
        if compound_ext.count(".") > 1 and lower_name.endswith(compound_ext):
            return mime, "text"
    raise UnsupportedAttachmentError(
        f"Unsupported attachment format '{ext or path.name}'. Supported: "
        "PNG, JPEG, WEBP, PDF, DOCX, PPTX, XLSX, TXT, MD, CSV, JSON, and source code files."
    )


def _bound_text(text: str, max_chars: int = MAX_EXTRACTED_ATTACHMENT_CHARS) -> tuple[str, bool]:
    if len(text) <= max_chars:
        return text, False
    suffix = f"\n... [truncated after {max_chars:,} characters; original length {len(text):,} chars]"
    return text[:max_chars] + suffix, True


def _extract_pdf_preview(path: Path) -> tuple[str, int | None]:
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        page_count = len(reader.pages)
        chunks: list[str] = []
        for idx, page in enumerate(reader.pages, start=1):
            page_txt = (page.extract_text() or "").strip()
            if page_txt:
                chunks.append(f"--- Page {idx} ---\n{page_txt}")
            if sum(len(c) for c in chunks) > MAX_EXTRACTED_ATTACHMENT_CHARS + 2000:
                break
        return "\n\n".join(chunks), page_count
    except Exception:
        return "", None


def _extract_docx_preview(path: Path) -> str:
    try:
        import docx

        doc = docx.Document(str(path))
        lines: list[str] = []
        for para in doc.paragraphs:
            if para.text.strip():
                style = para.style.name if para.style is not None else ""
                if style.startswith("Heading"):
                    lines.append(f"## {para.text.strip()}")
                else:
                    lines.append(para.text.strip())
        for t_idx, table in enumerate(doc.tables, start=1):
            rows_txt: list[str] = []
            for row in table.rows[:30]:
                cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                rows_txt.append(" | ".join(cells))
            if rows_txt:
                lines.append(f"[Table {t_idx}]\n" + "\n".join(rows_txt))
        return "\n\n".join(lines)
    except Exception:
        return ""


def _extract_pptx_preview(path: Path) -> tuple[str, int | None]:
    try:
        from pptx import Presentation

        prs = Presentation(str(path))
        slide_count = len(prs.slides)
        chunks: list[str] = []
        for idx, slide in enumerate(prs.slides, start=1):
            slide_lines: list[str] = [f"--- Slide {idx} ---"]
            for shape in slide.shapes:
                if getattr(shape, "has_text_frame", False) and shape.text_frame is not None:
                    txt = shape.text_frame.text.strip()
                    if txt:
                        slide_lines.append(txt)
                if getattr(shape, "has_table", False):
                    for row in shape.table.rows[:20]:
                        cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                        slide_lines.append(" | ".join(cells))
            chunks.append("\n".join(slide_lines))
        return "\n\n".join(chunks), slide_count
    except Exception:
        return "", None


def _extract_xlsx_preview(path: Path) -> tuple[str, int | None]:
    try:
        import openpyxl

        wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
        try:
            sheet_count = len(wb.sheetnames)
            chunks: list[str] = []
            for sheet_name in wb.sheetnames[:12]:
                ws = wb[sheet_name]
                rows_txt: list[str] = [f"--- Sheet: {sheet_name} ---"]
                for row_idx, row in enumerate(ws.iter_rows(values_only=True)):
                    if row_idx >= 50:
                        rows_txt.append("... [additional rows omitted]")
                        break
                    if any(v is not None for v in row):
                        rows_txt.append(" | ".join("" if v is None else str(v) for v in row))
                chunks.append("\n".join(rows_txt))
            return "\n\n".join(chunks), sheet_count
        finally:
            wb.close()
    except Exception:
        return "", None


def _extract_text_preview(path: Path, ext: str) -> str:
    raw_bytes = path.read_bytes()
    decoded = raw_bytes.decode("utf-8", errors="replace")
    if ext == ".json":
        try:
            parsed = json.loads(decoded)
            return json.dumps(parsed, indent=2, ensure_ascii=False)
        except Exception:
            return decoded
    if ext == ".csv":
        try:
            reader = csv.reader(io.StringIO(decoded))
            rows = []
            for idx, row in enumerate(reader):
                if idx >= 100:
                    rows.append("... [additional CSV rows omitted]")
                    break
                rows.append(" | ".join(row))
            return "\n".join(rows)
        except Exception:
            return decoded
    return decoded


def prepare_attachment(
    workspace: Path,
    requested_path: str | Path,
    *,
    policy: SecurityPolicy | None = None,
    vault: SecretVault | None = None,
    max_image_bytes: int = MAX_IMAGE_ATTACHMENT_BYTES,
    max_document_bytes: int = MAX_DOCUMENT_ATTACHMENT_BYTES,
    max_extracted_chars: int = MAX_EXTRACTED_ATTACHMENT_CHARS,
) -> FileAttachment:
    """Validate, inspect, and prepare a workspace file as a first-class ``FileAttachment``."""
    resolved = resolve_within_workspace(workspace, requested_path)
    if policy is not None:
        policy.assert_path_not_protected(resolved)
    if not resolved.exists():
        raise FileNotFoundError(f"Attachment not found inside workspace: {requested_path}")
    if not resolved.is_file():
        raise IsADirectoryError(f"Attachment path is not a file: {requested_path}")

    media_type, category = classify_attachment(resolved)
    size_bytes = resolved.stat().st_size
    limit = max_image_bytes if category == "image" else max_document_bytes
    if size_bytes > limit:
        raise AttachmentTooLargeError(
            f"Attachment '{resolved.name}' ({size_bytes:,} bytes) exceeds maximum allowed size "
            f"of {limit:,} bytes for {category} files."
        )

    canon_ws = workspace.resolve()
    try:
        rel_path = resolved.relative_to(canon_ws).as_posix()
    except ValueError:
        rel_path = resolved.name

    extracted_raw = ""
    page_count: int | None = None
    ext = resolved.suffix.lower()

    if category == "image":
        # Images are sent natively via multimodal blocks; never flattened to text
        extracted_raw = ""
    elif category == "pdf":
        extracted_raw, page_count = _extract_pdf_preview(resolved)
    elif category == "document" and ext == ".docx":
        extracted_raw = _extract_docx_preview(resolved)
    elif category == "presentation" and ext == ".pptx":
        extracted_raw, page_count = _extract_pptx_preview(resolved)
    elif category == "spreadsheet" and ext == ".xlsx":
        extracted_raw, page_count = _extract_xlsx_preview(resolved)
    else:
        extracted_raw = _extract_text_preview(resolved, ext)

    if vault is not None and extracted_raw:
        extracted_raw = vault.redact(extracted_raw)
    if extracted_raw:
        extracted_raw = sanitize_terminal_text(extracted_raw)

    bounded_text, truncated = _bound_text(extracted_raw, max_chars=max_extracted_chars)
    att_id = f"att_{secrets.token_hex(4)}"

    from em_harness.llm.base import FileAttachment

    return FileAttachment(
        id=att_id,
        name=resolved.name,
        path=rel_path,
        media_type=media_type,
        category=category,
        size_bytes=size_bytes,
        extracted_text=bounded_text,
        truncated=truncated,
        page_count=page_count,
    )


def hydrate_attachment_binary(
    workspace: Path,
    attachment: FileAttachment,
    *,
    policy: SecurityPolicy | None = None,
    max_image_bytes: int = MAX_IMAGE_ATTACHMENT_BYTES,
    max_inline_pdf_bytes: int = MAX_INLINE_PDF_BYTES,
) -> str:
    """Load base64 bytes for an image or inline PDF attachment inside ``workspace``.

    Returns an empty string if the attachment is not binary-multimodal, exceeds inline limits,
    or is no longer accessible inside ``workspace``.
    """
    if attachment.inline_b64:
        return attachment.inline_b64
    if attachment.category not in ("image", "pdf"):
        return ""
    try:
        resolved = resolve_within_workspace(workspace, attachment.path)
        if policy is not None:
            policy.assert_path_not_protected(resolved)
        if not resolved.is_file():
            return ""
        size = resolved.stat().st_size
        cap = max_image_bytes if attachment.category == "image" else max_inline_pdf_bytes
        if size > cap:
            return ""
        b64 = base64.b64encode(resolved.read_bytes()).decode("ascii")
        attachment.inline_b64 = b64
        return b64
    except Exception:
        return ""


def hydrate_messages_attachments(
    messages: Iterable[Message],
    workspace: Path,
    *,
    policy: SecurityPolicy | None = None,
) -> None:
    """Populate transient ``inline_b64`` on image/PDF attachments before provider serialization."""
    for msg in messages:
        if not msg.attachments:
            continue
        for att in msg.attachments:
            if att.category in ("image", "pdf") and not att.inline_b64:
                hydrate_attachment_binary(workspace, att, policy=policy)


def format_attachment_text_block(attachment: FileAttachment) -> str:
    """Render a non-binary or fallback attachment as a clean structured text block."""
    meta_parts = [f"type={attachment.media_type}", f"path={attachment.path}", f"size={attachment.size_bytes}B"]
    if attachment.page_count is not None:
        meta_parts.append(f"pages={attachment.page_count}")
    if attachment.truncated:
        meta_parts.append("truncated=true")
    header = f'<attachment name="{attachment.name}" ' + " ".join(meta_parts) + ">"
    body = attachment.extracted_text.strip()
    if not body:
        if attachment.category == "image":
            body = "[Image attachment binary unavailable for inline transmission]"
        else:
            body = "[No extractable text found; use document/OCR tools to inspect this file]"
    return f"{header}\n{body}\n</attachment>"


def format_attachment_chip_label(attachment: FileAttachment) -> str:
    """Concise human-readable badge text for TUI attachment previews."""
    size_kb = max(1, (attachment.size_bytes + 1023) // 1024)
    size_str = f"{size_kb}KB" if size_kb < 1024 else f"{size_kb / 1024:.1f}MB"
    ext = Path(attachment.name).suffix.lstrip(".").upper() or attachment.category.upper()
    return f"{attachment.name} ({ext} · {size_str})"
