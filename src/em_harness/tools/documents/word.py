"""Built-in Word (.docx) creation, reading, editing, and content appending tools."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from em_harness.security.policy import SecurityPolicy
from em_harness.security.secrets import SecretVault
from em_harness.tools.documents.common import (
    DEFAULT_TEXT_CAP,
    atomic_save_via_callback,
    clean_output,
    resolve_doc_read_path,
    resolve_doc_write_path,
    workspace_rel,
)


def _apply_docx_blocks(doc: Any, blocks: list[dict[str, Any]]) -> int:
    """Append structured blocks (heading, paragraph, bullets, table) to a python-docx Document."""
    from docx.shared import Pt, RGBColor

    added = 0
    for blk in blocks:
        if not isinstance(blk, dict):
            continue
        btype = str(blk.get("type", "paragraph")).strip().lower()
        if btype == "heading":
            text = str(blk.get("text", "") or "").strip()
            level = max(1, min(4, int(blk.get("level", 1) or 1)))
            if text:
                doc.add_heading(text, level=level)
                added += 1
        elif btype == "bullets":
            items = blk.get("items") or []
            for item in items:
                txt = str(item or "").strip()
                if txt:
                    doc.add_paragraph(txt, style="List Bullet")
                    added += 1
        elif btype == "table":
            headers = [str(h) for h in (blk.get("headers") or [])]
            rows = blk.get("rows") or []
            col_count = len(headers) if headers else (max((len(r) for r in rows), default=0))
            if col_count > 0:
                table = doc.add_table(rows=(1 if headers else 0) + len(rows), cols=col_count)
                try:
                    table.style = "Table Grid"
                except Exception:
                    pass
                r_offset = 0
                if headers:
                    for c_idx, h_text in enumerate(headers):
                        cell = table.cell(0, c_idx)
                        cell.text = h_text
                        for p in cell.paragraphs:
                            for run in p.runs:
                                run.bold = True
                    r_offset = 1
                for r_idx, row in enumerate(rows):
                    for c_idx in range(min(col_count, len(row))):
                        table.cell(r_offset + r_idx, c_idx).text = str(row[c_idx])
                added += 1
        else:
            text = str(blk.get("text", "") or "").strip()
            if text:
                p = doc.add_paragraph()
                run = p.add_run(text)
                if blk.get("bold"):
                    run.bold = True
                if blk.get("italic"):
                    run.italic = True
                if isinstance(blk.get("font_size"), (int, float)):
                    run.font.size = Pt(float(blk["font_size"]))
                if isinstance(blk.get("color"), str) and len(blk["color"].lstrip("#")) == 6:
                    hx = blk["color"].lstrip("#")
                    run.font.color.rgb = RGBColor(int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16))
                added += 1
    return added


def create_docx(
    workspace: Path,
    arguments: dict[str, Any],
    *,
    policy: SecurityPolicy | None = None,
    vault: SecretVault | None = None,
) -> dict[str, Any]:
    """Create a well-formatted Word (.docx) document inside `${workspace}`."""
    import docx
    from docx.shared import Inches, Pt

    raw_path = str(arguments.get("path", "") or "").strip()
    overwrite = bool(arguments.get("overwrite", False))
    target = resolve_doc_write_path(
        workspace, raw_path, policy=policy, overwrite=overwrite, expected_ext=".docx"
    )

    doc = docx.Document()
    for section in doc.sections:
        section.top_margin = Inches(0.85)
        section.bottom_margin = Inches(0.85)
        section.left_margin = Inches(0.9)
        section.right_margin = Inches(0.9)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = str(arguments.get("font_name", "Calibri") or "Calibri")
    normal_style.font.size = Pt(11)

    title = str(arguments.get("title", "") or "").strip()
    subtitle = str(arguments.get("subtitle", "") or "").strip()
    if title:
        doc.add_heading(title, level=0)
        doc.core_properties.title = title
    if subtitle:
        p = doc.add_paragraph(subtitle)
        if p.runs:
            p.runs[0].italic = True

    blocks_added = 0
    # Support both `sections` (structured convenience) and `blocks`
    for sec in arguments.get("sections") or []:
        if not isinstance(sec, dict):
            continue
        sec_blocks: list[dict[str, Any]] = []
        if sec.get("heading"):
            sec_blocks.append({"type": "heading", "text": sec["heading"], "level": sec.get("level", 1)})
        if sec.get("body"):
            for para in str(sec["body"]).split("\n\n"):
                if para.strip():
                    sec_blocks.append({"type": "paragraph", "text": para.strip()})
        if sec.get("paragraphs"):
            for para in sec["paragraphs"]:
                sec_blocks.append({"type": "paragraph", "text": str(para)})
        if sec.get("bullets"):
            sec_blocks.append({"type": "bullets", "items": list(sec["bullets"])})
        if sec.get("table") and isinstance(sec["table"], dict):
            sec_blocks.append({"type": "table", **sec["table"]})
        blocks_added += _apply_docx_blocks(doc, sec_blocks)

    if arguments.get("blocks"):
        blocks_added += _apply_docx_blocks(doc, list(arguments["blocks"]))

    if arguments.get("tables"):
        for tbl in arguments["tables"]:
            if isinstance(tbl, dict):
                blocks_added += _apply_docx_blocks(doc, [{"type": "table", **tbl}])

    atomic_save_via_callback(target, lambda tmp: doc.save(str(tmp)))
    return {
        "status": "created",
        "path": workspace_rel(workspace, target),
        "paragraph_count": len(doc.paragraphs),
        "table_count": len(doc.tables),
        "blocks_added": blocks_added,
    }


def read_docx(
    workspace: Path,
    arguments: dict[str, Any],
    *,
    policy: SecurityPolicy | None = None,
    vault: SecretVault | None = None,
) -> dict[str, Any]:
    """Read structured paragraphs, headings, metadata, and tables from a Word (.docx) file."""
    import docx

    resolved = resolve_doc_read_path(workspace, str(arguments.get("path", "")), policy=policy)
    max_chars = max(500, min(200_000, int(arguments.get("max_chars", DEFAULT_TEXT_CAP) or DEFAULT_TEXT_CAP)))

    doc = docx.Document(str(resolved))
    paragraphs: list[dict[str, Any]] = []
    acc = 0
    truncated = False
    for idx, p in enumerate(doc.paragraphs):
        txt = clean_output(p.text, vault)
        if not txt.strip():
            continue
        style_name = p.style.name if p.style is not None else "Normal"
        if acc + len(txt) > max_chars:
            txt = txt[: max(0, max_chars - acc)]
            truncated = True
        acc += len(txt)
        paragraphs.append({"index": idx, "style": style_name, "text": txt})
        if truncated:
            break

    tables: list[dict[str, Any]] = []
    for t_idx, table in enumerate(doc.tables):
        rows = [
            [clean_output(cell.text.strip(), vault) for cell in row.cells]
            for row in table.rows
        ]
        tables.append({"table_index": t_idx, "row_count": len(rows), "rows": rows})

    props = doc.core_properties
    return {
        "path": workspace_rel(workspace, resolved),
        "metadata": {
            "title": clean_output(props.title or "", vault),
            "author": clean_output(props.author or "", vault),
            "subject": clean_output(props.subject or "", vault),
        },
        "paragraph_count": len(doc.paragraphs),
        "table_count": len(tables),
        "truncated": truncated,
        "paragraphs": paragraphs,
        "tables": tables,
    }


def _replace_in_paragraph_preserving_runs(paragraph: Any, old: str, new: str) -> int:
    """Replace text inside a paragraph while preserving run-level formatting wherever possible."""
    if not old or old not in paragraph.text:
        return 0
    count = 0
    for run in paragraph.runs:
        if old in run.text:
            occurrences = run.text.count(old)
            run.text = run.text.replace(old, new)
            count += occurrences
    if count > 0:
        return count
    # Fallback when the target substring spans across run boundaries: preserve first run's style
    full = paragraph.text
    occurrences = full.count(old)
    if occurrences > 0 and paragraph.runs:
        paragraph.runs[0].text = full.replace(old, new)
        for extra in paragraph.runs[1:]:
            extra.text = ""
        return occurrences
    return 0


def edit_docx(
    workspace: Path,
    arguments: dict[str, Any],
    *,
    policy: SecurityPolicy | None = None,
    vault: SecretVault | None = None,
) -> dict[str, Any]:
    """Edit an existing Word (.docx) document while preserving styles and formatting."""
    import docx

    resolved = resolve_doc_read_path(workspace, str(arguments.get("path", "")), policy=policy)
    out_raw = str(arguments.get("output_path", "") or "").strip()
    overwrite = bool(arguments.get("overwrite", False))
    if out_raw:
        target = resolve_doc_write_path(
            workspace, out_raw, policy=policy, overwrite=overwrite, expected_ext=".docx"
        )
    else:
        target = resolve_doc_write_path(
            workspace, str(arguments.get("path", "")), policy=policy, allow_existing=True, expected_ext=".docx"
        )

    doc = docx.Document(str(resolved))
    replacements_applied = 0
    for rep in arguments.get("replacements") or []:
        if not isinstance(rep, dict):
            continue
        old = str(rep.get("old", rep.get("find", "")) or "")
        new = str(rep.get("new", rep.get("replace", "")) or "")
        if not old:
            continue
        for para in doc.paragraphs:
            replacements_applied += _replace_in_paragraph_preserving_runs(para, old, new)
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    for para in cell.paragraphs:
                        replacements_applied += _replace_in_paragraph_preserving_runs(para, old, new)

    paragraphs_updated = 0
    for upd in arguments.get("update_paragraphs") or []:
        if not isinstance(upd, dict):
            continue
        idx = int(upd.get("index", -1))
        text = str(upd.get("text", "") or "")
        if 0 <= idx < len(doc.paragraphs):
            para = doc.paragraphs[idx]
            if para.runs:
                para.runs[0].text = text
                for extra in para.runs[1:]:
                    extra.text = ""
            else:
                para.text = text
            paragraphs_updated += 1

    atomic_save_via_callback(target, lambda tmp: doc.save(str(tmp)))
    return {
        "status": "updated",
        "source": workspace_rel(workspace, resolved),
        "path": workspace_rel(workspace, target),
        "replacements_applied": replacements_applied,
        "paragraphs_updated": paragraphs_updated,
    }


def add_docx_content(
    workspace: Path,
    arguments: dict[str, Any],
    *,
    policy: SecurityPolicy | None = None,
    vault: SecretVault | None = None,
) -> dict[str, Any]:
    """Append headings, paragraphs, bullets, or tables to an existing Word (.docx) document."""
    import docx

    resolved = resolve_doc_read_path(workspace, str(arguments.get("path", "")), policy=policy)
    out_raw = str(arguments.get("output_path", "") or "").strip()
    overwrite = bool(arguments.get("overwrite", False))
    if out_raw:
        target = resolve_doc_write_path(
            workspace, out_raw, policy=policy, overwrite=overwrite, expected_ext=".docx"
        )
    else:
        target = resolve_doc_write_path(
            workspace, str(arguments.get("path", "")), policy=policy, allow_existing=True, expected_ext=".docx"
        )

    doc = docx.Document(str(resolved))
    blocks = list(arguments.get("blocks") or [])
    if arguments.get("heading"):
        blocks.insert(0, {"type": "heading", "text": arguments["heading"], "level": arguments.get("level", 1)})
    if arguments.get("text"):
        blocks.append({"type": "paragraph", "text": arguments["text"]})
    if arguments.get("bullets"):
        blocks.append({"type": "bullets", "items": list(arguments["bullets"])})
    if arguments.get("table") and isinstance(arguments["table"], dict):
        blocks.append({"type": "table", **arguments["table"]})

    added = _apply_docx_blocks(doc, blocks)
    atomic_save_via_callback(target, lambda tmp: doc.save(str(tmp)))
    return {
        "status": "appended",
        "source": workspace_rel(workspace, resolved),
        "path": workspace_rel(workspace, target),
        "blocks_added": added,
        "paragraph_count": len(doc.paragraphs),
        "table_count": len(doc.tables),
    }
