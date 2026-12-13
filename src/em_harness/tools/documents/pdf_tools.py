"""Built-in PDF reading, text extraction, table extraction, and page rendering tools."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from em_harness.security.paths import resolve_within_workspace
from em_harness.security.policy import SecurityPolicy
from em_harness.security.secrets import SecretVault
from em_harness.tools.documents.common import (
    DEFAULT_TEXT_CAP,
    clean_output,
    parse_page_selection,
    resolve_doc_read_path,
    workspace_rel,
)


def read_pdf(
    workspace: Path,
    arguments: dict[str, Any],
    *,
    policy: SecurityPolicy | None = None,
    vault: SecretVault | None = None,
) -> dict[str, Any]:
    """Read PDF metadata and page text, flagging pages that appear scanned (low text)."""
    from pypdf import PdfReader

    resolved = resolve_doc_read_path(workspace, str(arguments.get("path", "")), policy=policy)
    max_chars = max(500, min(200_000, int(arguments.get("max_chars", DEFAULT_TEXT_CAP) or DEFAULT_TEXT_CAP)))

    reader = PdfReader(str(resolved))
    total_pages = len(reader.pages)
    selected = parse_page_selection(arguments.get("pages"), total_pages)
    if arguments.get("start_page") is not None or arguments.get("end_page") is not None:
        sp = max(1, int(arguments.get("start_page", 1) or 1))
        ep = min(total_pages, int(arguments.get("end_page", total_pages) or total_pages))
        selected = list(range(sp, max(sp, ep) + 1)) if total_pages > 0 else []

    raw_meta = reader.metadata or {}
    metadata = {
        "title": clean_output(str(raw_meta.get("/Title", "") or ""), vault),
        "author": clean_output(str(raw_meta.get("/Author", "") or ""), vault),
        "subject": clean_output(str(raw_meta.get("/Subject", "") or ""), vault),
        "creator": clean_output(str(raw_meta.get("/Creator", "") or ""), vault),
    }

    pages_out: list[dict[str, Any]] = []
    likely_scanned_pages: list[int] = []
    acc_chars = 0
    truncated = False
    for pnum in selected:
        txt = clean_output((reader.pages[pnum - 1].extract_text() or "").strip(), vault)
        if len(txt) < 20:
            likely_scanned_pages.append(pnum)
        if acc_chars + len(txt) > max_chars:
            remaining = max(0, max_chars - acc_chars)
            txt = txt[:remaining]
            truncated = True
        acc_chars += len(txt)
        pages_out.append({"page": pnum, "char_count": len(txt), "text": txt})
        if truncated:
            break

    return {
        "path": workspace_rel(workspace, resolved),
        "page_count": total_pages,
        "metadata": metadata,
        "likely_scanned_pages": likely_scanned_pages,
        "truncated": truncated,
        "pages": pages_out,
    }


def extract_pdf_text(
    workspace: Path,
    arguments: dict[str, Any],
    *,
    policy: SecurityPolicy | None = None,
    vault: SecretVault | None = None,
) -> dict[str, Any]:
    """Extract plain text from selected PDF pages."""
    data = read_pdf(workspace, arguments, policy=policy, vault=vault)
    combined = "\n\n".join(
        f"--- Page {p['page']} ---\n{p['text']}" for p in data["pages"] if p["text"]
    )
    return {
        "path": data["path"],
        "page_count": data["page_count"],
        "likely_scanned_pages": data["likely_scanned_pages"],
        "truncated": data["truncated"],
        "text": combined,
    }


def extract_pdf_tables(
    workspace: Path,
    arguments: dict[str, Any],
    *,
    policy: SecurityPolicy | None = None,
    vault: SecretVault | None = None,
) -> dict[str, Any]:
    """Extract structured tables from PDF pages using pdfplumber."""
    import pdfplumber

    resolved = resolve_doc_read_path(workspace, str(arguments.get("path", "")), policy=policy)
    tables_out: list[dict[str, Any]] = []
    with pdfplumber.open(str(resolved)) as pdf:
        total_pages = len(pdf.pages)
        selected = parse_page_selection(arguments.get("pages"), total_pages)
        for pnum in selected:
            page = pdf.pages[pnum - 1]
            extracted = page.extract_tables() or []
            for t_idx, raw_table in enumerate(extracted, start=1):
                cleaned_rows = [
                    [clean_output(str(cell or "").strip(), vault) for cell in row]
                    for row in raw_table
                    if row is not None
                ]
                if cleaned_rows:
                    tables_out.append(
                        {
                            "page": pnum,
                            "table_index": t_idx,
                            "row_count": len(cleaned_rows),
                            "rows": cleaned_rows,
                        }
                    )
    return {
        "path": workspace_rel(workspace, resolved),
        "page_count": total_pages,
        "table_count": len(tables_out),
        "tables": tables_out,
    }


def render_pdf_pages(
    workspace: Path,
    arguments: dict[str, Any],
    *,
    policy: SecurityPolicy | None = None,
    vault: SecretVault | None = None,
) -> dict[str, Any]:
    """Render PDF pages to PNG images inside a workspace directory via pypdfium2."""
    import pypdfium2 as pdfium

    resolved = resolve_doc_read_path(workspace, str(arguments.get("path", "")), policy=policy)
    raw_out_dir = str(arguments.get("output_dir", "") or "").strip()
    if not raw_out_dir:
        raw_out_dir = f"{resolved.stem}_pages"
    out_dir = resolve_within_workspace(workspace, raw_out_dir)
    if policy is not None:
        policy.assert_path_not_protected(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dpi = max(72, min(300, int(arguments.get("dpi", 150) or 150)))
    overwrite = bool(arguments.get("overwrite", False))
    scale = dpi / 72.0

    pdf = pdfium.PdfDocument(str(resolved))
    rendered_files: list[str] = []
    try:
        total_pages = len(pdf)
        selected = parse_page_selection(arguments.get("pages"), total_pages)[:25]
        for pnum in selected:
            target = resolve_within_workspace(workspace, out_dir / f"page_{pnum:03d}.png")
            if policy is not None:
                policy.assert_path_not_protected(target)
            if target.exists() and not overwrite:
                raise FileExistsError(
                    f"Rendered page already exists: '{workspace_rel(workspace, target)}'. "
                    "Pass overwrite=true or a different output_dir."
                )
            page = pdf[pnum - 1]
            bitmap = page.render(scale=scale)
            pil_img = bitmap.to_pil()
            try:
                pil_img.save(target, format="PNG")
            finally:
                pil_img.close()
                bitmap.close()
                page.close()
            rendered_files.append(workspace_rel(workspace, target))
    finally:
        pdf.close()

    return {
        "source": workspace_rel(workspace, resolved),
        "output_dir": workspace_rel(workspace, out_dir),
        "dpi": dpi,
        "total_pages": total_pages,
        "rendered_pages": rendered_files,
    }
