"""Unified document inspection, text extraction, metadata, tables, and page listing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from em_harness.security.policy import SecurityPolicy
from em_harness.security.secrets import SecretVault
from em_harness.tools.documents.common import (
    DEFAULT_TEXT_CAP,
    clean_output,
    resolve_doc_read_path,
    workspace_rel,
)
from em_harness.tools.documents.excel import read_workbook
from em_harness.tools.documents.ocr import extract_scanned_document_text, ocr_image_file
from em_harness.tools.documents.pdf_tools import extract_pdf_tables, extract_pdf_text, read_pdf
from em_harness.tools.documents.powerpoint import read_presentation
from em_harness.tools.documents.word import read_docx


def inspect_document(
    workspace: Path,
    arguments: dict[str, Any],
    *,
    policy: SecurityPolicy | None = None,
    vault: SecretVault | None = None,
) -> dict[str, Any]:
    """Inspect any supported document (DOCX, PPTX, XLSX, PDF, Markdown, Text, Image)."""
    resolved = resolve_doc_read_path(workspace, str(arguments.get("path", "")), policy=policy)
    ext = resolved.suffix.lower()
    rel = workspace_rel(workspace, resolved)
    size = resolved.stat().st_size

    if ext == ".docx":
        data = read_docx(workspace, {"path": rel, "max_chars": 4000}, policy=policy, vault=vault)
        headings = [p["text"] for p in data["paragraphs"] if p["style"].startswith("Heading")]
        return {
            "path": rel,
            "format": "docx",
            "size_bytes": size,
            "metadata": data["metadata"],
            "paragraph_count": data["paragraph_count"],
            "table_count": data["table_count"],
            "headings": headings[:25],
            "preview": "\n".join(p["text"] for p in data["paragraphs"][:12])[:2000],
        }
    if ext == ".pptx":
        data = read_presentation(workspace, {"path": rel}, policy=policy, vault=vault)
        return {
            "path": rel,
            "format": "pptx",
            "size_bytes": size,
            "slide_count": data["slide_count"],
            "slide_titles": [s["title"] for s in data["slides"]],
            "validation": data["validation"],
        }
    if ext == ".xlsx":
        data = read_workbook(workspace, {"path": rel, "max_rows": 10}, policy=policy, vault=vault)
        return {
            "path": rel,
            "format": "xlsx",
            "size_bytes": size,
            "sheet_names": data["sheet_names"],
            "sheets_summary": [
                {"name": s["name"], "max_row": s["max_row"], "max_column": s["max_column"]}
                for s in data["sheets"]
            ],
        }
    if ext == ".pdf":
        data = read_pdf(workspace, {"path": rel, "max_chars": 4000}, policy=policy, vault=vault)
        return {
            "path": rel,
            "format": "pdf",
            "size_bytes": size,
            "page_count": data["page_count"],
            "metadata": data["metadata"],
            "likely_scanned_pages": data["likely_scanned_pages"],
            "preview": "\n\n".join(p["text"] for p in data["pages"][:3])[:2000],
        }
    if ext in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}:
        from PIL import Image

        with Image.open(resolved) as img:
            w, h = img.size
            mode = img.mode
            fmt = img.format or ext.lstrip(".").upper()
        return {
            "path": rel,
            "format": "image",
            "image_format": fmt,
            "size_bytes": size,
            "width": w,
            "height": h,
            "color_mode": mode,
            "hint": "Use ocr_image or extract_scanned_document_text to extract text from this image.",
        }
    text = clean_output(resolved.read_text(encoding="utf-8", errors="replace"), vault)
    return {
        "path": rel,
        "format": ext.lstrip(".") or "text",
        "size_bytes": size,
        "line_count": len(text.splitlines()),
        "char_count": len(text),
        "preview": text[:2000],
    }


def extract_document_text(
    workspace: Path,
    arguments: dict[str, Any],
    *,
    policy: SecurityPolicy | None = None,
    vault: SecretVault | None = None,
) -> dict[str, Any]:
    """Extract clean text from DOCX, PPTX, XLSX, PDF (with OCR option), Markdown, Text, or Image."""
    resolved = resolve_doc_read_path(workspace, str(arguments.get("path", "")), policy=policy)
    ext = resolved.suffix.lower()
    rel = workspace_rel(workspace, resolved)
    max_chars = max(500, min(200_000, int(arguments.get("max_chars", DEFAULT_TEXT_CAP) or DEFAULT_TEXT_CAP)))
    start_index = max(0, int(arguments.get("start_index", 0) or 0))

    full_text = ""
    if ext == ".docx":
        data = read_docx(workspace, {"path": rel, "max_chars": 200_000}, policy=policy, vault=vault)
        full_text = "\n\n".join(p["text"] for p in data["paragraphs"])
    elif ext == ".pptx":
        data = read_presentation(workspace, {"path": rel}, policy=policy, vault=vault)
        chunks = [f"--- Slide {s['slide_index']} ---\n" + "\n".join(s["texts"]) for s in data["slides"]]
        full_text = "\n\n".join(chunks)
    elif ext == ".xlsx":
        data = read_workbook(workspace, {"path": rel, "max_rows": 500}, policy=policy, vault=vault)
        chunks = []
        for s in data["sheets"]:
            rows = [" | ".join("" if c is None else str(c) for c in r) for r in s["rows"]]
            chunks.append(f"--- Sheet: {s['name']} ---\n" + "\n".join(rows))
        full_text = "\n\n".join(chunks)
    elif ext == ".pdf":
        data = extract_pdf_text(workspace, {"path": rel, "max_chars": 200_000}, policy=policy, vault=vault)
        full_text = data["text"]
        if not full_text.strip() and bool(arguments.get("ocr_fallback", True)):
            scanned = extract_scanned_document_text(workspace, {"path": rel}, policy=policy, vault=vault)
            full_text = scanned["text"]
    elif ext in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}:
        ocr = ocr_image_file(workspace, {"path": rel}, policy=policy, vault=vault)
        full_text = ocr["text"]
    else:
        full_text = clean_output(resolved.read_text(encoding="utf-8", errors="replace"), vault)

    sliced = full_text[start_index : start_index + max_chars]
    return {
        "path": rel,
        "format": ext.lstrip(".") or "text",
        "total_length": len(full_text),
        "start_index": start_index,
        "truncated": (start_index + len(sliced)) < len(full_text),
        "text": sliced,
    }


def extract_document_metadata(
    workspace: Path,
    arguments: dict[str, Any],
    *,
    policy: SecurityPolicy | None = None,
    vault: SecretVault | None = None,
) -> dict[str, Any]:
    """Extract structured metadata from a supported document."""
    resolved = resolve_doc_read_path(workspace, str(arguments.get("path", "")), policy=policy)
    ext = resolved.suffix.lower()
    rel = workspace_rel(workspace, resolved)
    base: dict[str, Any] = {
        "path": rel,
        "format": ext.lstrip(".") or "unknown",
        "size_bytes": resolved.stat().st_size,
    }
    if ext == ".docx":
        import docx

        doc = docx.Document(str(resolved))
        props = doc.core_properties
        base.update(
            {
                "title": clean_output(props.title or "", vault),
                "author": clean_output(props.author or "", vault),
                "subject": clean_output(props.subject or "", vault),
                "paragraph_count": len(doc.paragraphs),
                "table_count": len(doc.tables),
            }
        )
    elif ext == ".pptx":
        from pptx import Presentation

        prs = Presentation(str(resolved))
        props = prs.core_properties
        base.update(
            {
                "title": clean_output(props.title or "", vault),
                "author": clean_output(props.author or "", vault),
                "slide_count": len(prs.slides),
            }
        )
    elif ext == ".xlsx":
        import openpyxl

        wb = openpyxl.load_workbook(str(resolved), read_only=True)
        try:
            props = wb.properties
            base.update(
                {
                    "title": clean_output(props.title or "", vault),
                    "author": clean_output(props.creator or "", vault),
                    "sheet_count": len(wb.sheetnames),
                    "sheet_names": list(wb.sheetnames),
                }
            )
        finally:
            wb.close()
    elif ext == ".pdf":
        data = read_pdf(workspace, {"path": rel, "max_chars": 500}, policy=policy, vault=vault)
        base.update({"page_count": data["page_count"], **data["metadata"]})
    return base


def extract_tables(
    workspace: Path,
    arguments: dict[str, Any],
    *,
    policy: SecurityPolicy | None = None,
    vault: SecretVault | None = None,
) -> dict[str, Any]:
    """Extract tables across DOCX, PPTX, XLSX, and PDF documents."""
    resolved = resolve_doc_read_path(workspace, str(arguments.get("path", "")), policy=policy)
    ext = resolved.suffix.lower()
    rel = workspace_rel(workspace, resolved)
    if ext == ".pdf":
        return extract_pdf_tables(workspace, arguments, policy=policy, vault=vault)
    if ext == ".docx":
        data = read_docx(workspace, {"path": rel}, policy=policy, vault=vault)
        return {"path": rel, "format": "docx", "table_count": len(data["tables"]), "tables": data["tables"]}
    if ext == ".pptx":
        data = read_presentation(workspace, {"path": rel}, policy=policy, vault=vault)
        tables = []
        for s in data["slides"]:
            for t_idx, rows in enumerate(s["tables"], start=1):
                tables.append({"slide_index": s["slide_index"], "table_index": t_idx, "rows": rows})
        return {"path": rel, "format": "pptx", "table_count": len(tables), "tables": tables}
    if ext == ".xlsx":
        data = read_workbook(workspace, arguments, policy=policy, vault=vault)
        tables = [{"sheet": s["name"], "rows": s["rows"]} for s in data["sheets"]]
        return {"path": rel, "format": "xlsx", "table_count": len(tables), "tables": tables}
    raise ValueError(f"Table extraction is supported for PDF, DOCX, PPTX, and XLSX (got '{ext}').")


def list_document_pages(
    workspace: Path,
    arguments: dict[str, Any],
    *,
    policy: SecurityPolicy | None = None,
    vault: SecretVault | None = None,
) -> dict[str, Any]:
    """List pages (PDF), slides (PPTX), worksheets (XLSX), or sections/headings (DOCX/MD)."""
    resolved = resolve_doc_read_path(workspace, str(arguments.get("path", "")), policy=policy)
    ext = resolved.suffix.lower()
    rel = workspace_rel(workspace, resolved)
    if ext == ".pdf":
        data = read_pdf(workspace, {"path": rel, "max_chars": 200_000}, policy=policy, vault=vault)
        return {
            "path": rel,
            "format": "pdf",
            "count": data["page_count"],
            "pages": [
                {
                    "page": p["page"],
                    "char_count": p["char_count"],
                    "likely_scanned": p["page"] in data["likely_scanned_pages"],
                    "snippet": p["text"][:140],
                }
                for p in data["pages"]
            ],
        }
    if ext == ".pptx":
        data = read_presentation(workspace, {"path": rel}, policy=policy, vault=vault)
        return {
            "path": rel,
            "format": "pptx",
            "count": data["slide_count"],
            "pages": [
                {"slide_index": s["slide_index"], "title": s["title"], "table_count": len(s["tables"])}
                for s in data["slides"]
            ],
        }
    if ext == ".xlsx":
        data = read_workbook(workspace, {"path": rel, "max_rows": 5}, policy=policy, vault=vault)
        return {
            "path": rel,
            "format": "xlsx",
            "count": len(data["sheets"]),
            "pages": [
                {"sheet": s["name"], "max_row": s["max_row"], "max_column": s["max_column"]}
                for s in data["sheets"]
            ],
        }
    if ext == ".docx":
        data = read_docx(workspace, {"path": rel}, policy=policy, vault=vault)
        headings = [
            {"paragraph_index": p["index"], "style": p["style"], "text": p["text"]}
            for p in data["paragraphs"]
            if p["style"].startswith("Heading")
        ]
        return {"path": rel, "format": "docx", "count": len(headings), "pages": headings}
    lines = clean_output(resolved.read_text(encoding="utf-8", errors="replace"), vault).splitlines()
    headings = [
        {"line": idx, "text": ln.strip()}
        for idx, ln in enumerate(lines, start=1)
        if ln.lstrip().startswith("#")
    ]
    return {"path": rel, "format": ext.lstrip(".") or "text", "count": len(headings), "pages": headings}
