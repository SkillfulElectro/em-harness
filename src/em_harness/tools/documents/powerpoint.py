"""Built-in PowerPoint (.pptx) authoring, inspection, editing, charts, images & quality validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from em_harness.security.policy import SecurityPolicy
from em_harness.security.secrets import SecretVault
from em_harness.tools.documents.common import (
    atomic_save_via_callback,
    clean_output,
    resolve_doc_read_path,
    resolve_doc_write_path,
    workspace_rel,
)


@dataclass(frozen=True, slots=True)
class SlideTheme:
    name: str
    bg_hex: str
    surface_hex: str
    title_hex: str
    body_hex: str
    muted_hex: str
    accent_hex: str
    font_display: str = "Calibri"
    font_body: str = "Calibri"


SLIDE_THEMES: dict[str, SlideTheme] = {
    "executive_navy": SlideTheme(
        name="executive_navy",
        bg_hex="0F172A",
        surface_hex="1E293B",
        title_hex="F8FAFC",
        body_hex="E2E8F0",
        muted_hex="94A3B8",
        accent_hex="38BDF8",
    ),
    "editorial_light": SlideTheme(
        name="editorial_light",
        bg_hex="F8FAFC",
        surface_hex="FFFFFF",
        title_hex="0F172A",
        body_hex="334155",
        muted_hex="64748B",
        accent_hex="2563EB",
    ),
    "slate_modern": SlideTheme(
        name="slate_modern",
        bg_hex="111827",
        surface_hex="1F2937",
        title_hex="F9FAFB",
        body_hex="D1D5DB",
        muted_hex="9CA3AF",
        accent_hex="10B981",
    ),
    "emerald_clean": SlideTheme(
        name="emerald_clean",
        bg_hex="FFFFFF",
        surface_hex="F1F5F9",
        title_hex="064E3B",
        body_hex="1E293B",
        muted_hex="64748B",
        accent_hex="059669",
    ),
}


def _rgb(hex_str: str) -> Any:
    from pptx.dml.color import RGBColor

    h = hex_str.lstrip("#")
    return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _set_slide_background(slide: Any, hex_color: str) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = _rgb(hex_color)


def _add_textbox(
    slide: Any,
    left: float,
    top: float,
    width: float,
    height: float,
    *,
    text: str = "",
    font_name: str = "Calibri",
    font_size: float = 16,
    color_hex: str = "0F172A",
    bold: bool = False,
    align: str = "left",
) -> Any:
    from pptx.enum.text import PP_ALIGN
    from pptx.util import Inches, Pt

    align_map = {
        "left": PP_ALIGN.LEFT,
        "center": PP_ALIGN.CENTER,
        "right": PP_ALIGN.RIGHT,
    }
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.alignment = align_map.get(align, PP_ALIGN.LEFT)
    p.font.name = font_name
    p.font.size = Pt(font_size)
    p.font.bold = bold
    p.font.color.rgb = _rgb(color_hex)
    return box


def _add_accent_rule(slide: Any, left: float, top: float, width: float, height: float, hex_color: str) -> None:
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.util import Inches

    shape = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = _rgb(hex_color)
    shape.line.fill.background()


def _add_surface_card(
    slide: Any, left: float, top: float, width: float, height: float, fill_hex: str
) -> Any:
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.util import Inches

    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = _rgb(fill_hex)
    shape.line.fill.background()
    return shape


def _populate_bullets(
    slide: Any,
    left: float,
    top: float,
    width: float,
    height: float,
    items: list[str],
    theme: SlideTheme,
    *,
    font_size: float = 18,
) -> Any:
    from pptx.util import Inches, Pt

    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.text = f"•  {str(item).strip()}"
        p.space_after = Pt(10)
        p.font.name = theme.font_body
        p.font.size = Pt(font_size)
        p.font.color.rgb = _rgb(theme.body_hex)
    return box


def _add_slide_table(
    slide: Any,
    headers: list[str],
    rows: list[list[Any]],
    theme: SlideTheme,
    *,
    left: float = 0.75,
    top: float = 1.85,
    width: float = 11.8,
    height: float = 4.6,
) -> Any:
    from pptx.util import Inches, Pt

    col_count = len(headers) if headers else max((len(r) for r in rows), default=0)
    if col_count == 0:
        return None
    row_count = (1 if headers else 0) + len(rows)
    table_shape = slide.shapes.add_table(
        row_count, col_count, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    table = table_shape.table
    r_offset = 0
    if headers:
        for c_idx, h in enumerate(headers):
            cell = table.cell(0, c_idx)
            cell.text = str(h)
            cell.fill.solid()
            cell.fill.fore_color.rgb = _rgb(theme.accent_hex)
            for p in cell.text_frame.paragraphs:
                p.font.name = theme.font_display
                p.font.size = Pt(13)
                p.font.bold = True
                p.font.color.rgb = _rgb("FFFFFF")
        r_offset = 1
    for r_idx, row in enumerate(rows):
        for c_idx in range(min(col_count, len(row))):
            cell = table.cell(r_offset + r_idx, c_idx)
            cell.text = str(row[c_idx])
            cell.fill.solid()
            cell.fill.fore_color.rgb = _rgb(theme.surface_hex if r_idx % 2 == 0 else theme.bg_hex)
            for p in cell.text_frame.paragraphs:
                p.font.name = theme.font_body
                p.font.size = Pt(12)
                p.font.color.rgb = _rgb(theme.body_hex)
    return table_shape


def _render_structured_slide(
    prs: Any,
    spec: dict[str, Any],
    theme: SlideTheme,
    slide_number: int,
) -> Any:
    """Create one cleanly designed 16:9 slide following visual hierarchy and alignment rules."""
    blank_layout = prs.slide_layouts[6] if len(prs.slide_layouts) > 6 else prs.slide_layouts[-1]
    slide = prs.slides.add_slide(blank_layout)
    _set_slide_background(slide, theme.bg_hex)

    layout = str(spec.get("layout", "bullets") or "bullets").strip().lower()
    title = str(spec.get("title", "") or "").strip()
    subtitle = str(spec.get("subtitle", "") or "").strip()
    bullets = [str(b) for b in (spec.get("bullets") or []) if str(b).strip()]
    body = str(spec.get("body", "") or "").strip()
    notes = str(spec.get("notes", "") or "").strip()

    if layout == "title":
        _add_accent_rule(slide, 0.85, 2.1, 1.4, 0.08, theme.accent_hex)
        _add_textbox(
            slide, 0.85, 2.35, 11.5, 1.6,
            text=title or "Presentation Title",
            font_name=theme.font_display, font_size=42, color_hex=theme.title_hex, bold=True,
        )
        if subtitle:
            _add_textbox(
                slide, 0.85, 4.1, 10.5, 1.1,
                text=subtitle,
                font_name=theme.font_body, font_size=20, color_hex=theme.muted_hex,
            )
    elif layout == "section":
        _add_accent_rule(slide, 0.85, 2.7, 1.2, 0.08, theme.accent_hex)
        _add_textbox(
            slide, 0.85, 2.95, 11.5, 1.4,
            text=title or "Section",
            font_name=theme.font_display, font_size=36, color_hex=theme.title_hex, bold=True,
        )
        if subtitle:
            _add_textbox(
                slide, 0.85, 4.45, 10.5, 0.9,
                text=subtitle,
                font_name=theme.font_body, font_size=18, color_hex=theme.muted_hex,
            )
    else:
        # Standard content slide header with subtle accent rule and consistent margins (0.75 in)
        if title:
            _add_textbox(
                slide, 0.75, 0.45, 11.3, 0.75,
                text=title,
                font_name=theme.font_display, font_size=28, color_hex=theme.title_hex, bold=True,
            )
            _add_accent_rule(slide, 0.75, 1.28, 11.83, 0.03, theme.accent_hex)
        if subtitle:
            _add_textbox(
                slide, 0.75, 1.38, 11.8, 0.42,
                text=subtitle,
                font_name=theme.font_body, font_size=14, color_hex=theme.muted_hex,
            )
        content_top = 1.9 if subtitle else 1.55

        if layout == "two_column" and isinstance(spec.get("columns"), list) and len(spec["columns"]) >= 2:
            cols = spec["columns"][:2]
            for c_idx, col in enumerate(cols):
                col_left = 0.75 + c_idx * 6.08
                _add_surface_card(slide, col_left, content_top, 5.75, 4.85, theme.surface_hex)
                col_heading = str(col.get("heading", "") or "").strip() if isinstance(col, dict) else ""
                if col_heading:
                    _add_textbox(
                        slide, col_left + 0.3, content_top + 0.25, 5.15, 0.55,
                        text=col_heading,
                        font_name=theme.font_display, font_size=18, color_hex=theme.accent_hex, bold=True,
                    )
                col_bullets = col.get("bullets") if isinstance(col, dict) else None
                col_body = str(col.get("body", "") if isinstance(col, dict) else col).strip()
                inner_top = content_top + (0.9 if col_heading else 0.3)
                if col_bullets:
                    _populate_bullets(
                        slide, col_left + 0.3, inner_top, 5.15, 3.7,
                        [str(x) for x in col_bullets], theme, font_size=15,
                    )
                elif col_body:
                    _add_textbox(
                        slide, col_left + 0.3, inner_top, 5.15, 3.7,
                        text=col_body,
                        font_name=theme.font_body, font_size=15, color_hex=theme.body_hex,
                    )
        elif layout == "metrics" and isinstance(spec.get("metrics"), list):
            metrics = spec["metrics"][:4]
            count = max(1, len(metrics))
            gap = 0.35
            card_w = (11.83 - gap * (count - 1)) / count
            for m_idx, metric in enumerate(metrics):
                m_left = 0.75 + m_idx * (card_w + gap)
                _add_surface_card(slide, m_left, content_top + 0.2, card_w, 2.5, theme.surface_hex)
                val = str(metric.get("value", "") if isinstance(metric, dict) else metric)
                lbl = str(metric.get("label", "") if isinstance(metric, dict) else "")
                delta = str(metric.get("detail", "") if isinstance(metric, dict) else "")
                _add_textbox(
                    slide, m_left + 0.25, content_top + 0.45, card_w - 0.5, 0.9,
                    text=val, font_name=theme.font_display, font_size=34, color_hex=theme.accent_hex, bold=True,
                )
                _add_textbox(
                    slide, m_left + 0.25, content_top + 1.45, card_w - 0.5, 0.55,
                    text=lbl, font_name=theme.font_body, font_size=15, color_hex=theme.title_hex, bold=True,
                )
                if delta:
                    _add_textbox(
                        slide, m_left + 0.25, content_top + 2.0, card_w - 0.5, 0.5,
                        text=delta, font_name=theme.font_body, font_size=12, color_hex=theme.muted_hex,
                    )
            if bullets:
                _populate_bullets(slide, 0.75, content_top + 3.0, 11.8, 2.1, bullets, theme, font_size=15)
        elif layout == "table" and isinstance(spec.get("table"), dict):
            tbl = spec["table"]
            _add_slide_table(
                slide,
                [str(h) for h in (tbl.get("headers") or [])],
                list(tbl.get("rows") or []),
                theme,
                left=0.75,
                top=content_top,
                width=11.83,
                height=4.7,
            )
        else:
            if bullets:
                _populate_bullets(slide, 0.75, content_top, 11.8, 4.9, bullets, theme, font_size=18)
            elif body:
                _add_textbox(
                    slide, 0.75, content_top, 11.8, 4.9,
                    text=body,
                    font_name=theme.font_body, font_size=17, color_hex=theme.body_hex,
                )
            if isinstance(spec.get("table"), dict):
                tbl = spec["table"]
                _add_slide_table(
                    slide,
                    [str(h) for h in (tbl.get("headers") or [])],
                    list(tbl.get("rows") or []),
                    theme,
                    left=0.75,
                    top=content_top + 2.2,
                    width=11.83,
                    height=2.6,
                )

    # Subtle slide number footer (except cover slide)
    if layout != "title":
        _add_textbox(
            slide, 11.7, 7.0, 0.9, 0.35,
            text=str(slide_number),
            font_name=theme.font_body, font_size=10, color_hex=theme.muted_hex, align="right",
        )

    if notes:
        slide.notes_slide.notes_text_frame.text = notes
    return slide


def validate_presentation_quality(prs: Any) -> dict[str, Any]:
    """Audit slide structure, text density, empty slides, and shape overlaps."""
    warnings: list[str] = []
    slide_w = int(prs.slide_width or 0)
    slide_h = int(prs.slide_height or 0)
    for idx, slide in enumerate(prs.slides, start=1):
        text_chars = 0
        text_boxes: list[tuple[int, int, int, int]] = []
        for shape in slide.shapes:
            if getattr(shape, "has_text_frame", False) and shape.text_frame is not None:
                txt = shape.text_frame.text.strip()
                if txt:
                    text_chars += len(txt)
                    text_boxes.append(
                        (int(shape.left), int(shape.top), int(shape.left + shape.width), int(shape.top + shape.height))
                    )
            # Bounds check
            if slide_w and (int(shape.left) < 0 or int(shape.left + shape.width) > slide_w + 50_000):
                warnings.append(f"Slide {idx}: shape '{shape.name}' extends beyond horizontal slide bounds.")
            if slide_h and (int(shape.top) < 0 or int(shape.top + shape.height) > slide_h + 50_000):
                warnings.append(f"Slide {idx}: shape '{shape.name}' extends beyond vertical slide bounds.")
        if text_chars == 0 and len(slide.shapes) == 0:
            warnings.append(f"Slide {idx}: slide is completely empty.")
        if text_chars > 1400:
            warnings.append(
                f"Slide {idx}: dense text ({text_chars} chars) — consider splitting across two slides."
            )
        # Check text-box overlaps
        for i in range(len(text_boxes)):
            ax1, ay1, ax2, ay2 = text_boxes[i]
            for j in range(i + 1, len(text_boxes)):
                bx1, by1, bx2, by2 = text_boxes[j]
                if ax1 < bx2 and ax2 > bx1 and ay1 < by2 and ay2 > by1:
                    warnings.append(f"Slide {idx}: overlapping text containers detected.")
                    break
    return {
        "valid": len(warnings) == 0,
        "slide_count": len(prs.slides),
        "warnings": warnings,
    }


def create_presentation(
    workspace: Path,
    arguments: dict[str, Any],
    *,
    policy: SecurityPolicy | None = None,
    vault: SecretVault | None = None,
) -> dict[str, Any]:
    """Create a professional 16:9 PowerPoint (.pptx) deck with theme and quality validation."""
    from pptx import Presentation
    from pptx.util import Inches

    raw_path = str(arguments.get("path", "") or "").strip()
    overwrite = bool(arguments.get("overwrite", False))
    target = resolve_doc_write_path(
        workspace, raw_path, policy=policy, overwrite=overwrite, expected_ext=".pptx"
    )

    theme_key = str(arguments.get("theme", "editorial_light") or "editorial_light").strip().lower()
    theme = SLIDE_THEMES.get(theme_key, SLIDE_THEMES["editorial_light"])

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    title = str(arguments.get("title", "") or "").strip()
    subtitle = str(arguments.get("subtitle", "") or "").strip()
    slides_spec = list(arguments.get("slides") or [])

    if title:
        prs.core_properties.title = title
        if not slides_spec or str(slides_spec[0].get("layout", "")).lower() != "title":
            slides_spec.insert(0, {"layout": "title", "title": title, "subtitle": subtitle})

    if not slides_spec:
        slides_spec = [{"layout": "title", "title": title or "Untitled Presentation", "subtitle": subtitle}]

    for idx, spec in enumerate(slides_spec, start=1):
        if isinstance(spec, dict):
            _render_structured_slide(prs, spec, theme, slide_number=idx)

    validation = validate_presentation_quality(prs)
    atomic_save_via_callback(target, lambda tmp: prs.save(str(tmp)))
    return {
        "status": "created",
        "path": workspace_rel(workspace, target),
        "theme": theme.name,
        "slide_count": len(prs.slides),
        "validation": validation,
    }


def read_presentation(
    workspace: Path,
    arguments: dict[str, Any],
    *,
    policy: SecurityPolicy | None = None,
    vault: SecretVault | None = None,
) -> dict[str, Any]:
    """Read all slides, text, tables, notes, and quality audit from a PPTX file."""
    from pptx import Presentation

    resolved = resolve_doc_read_path(workspace, str(arguments.get("path", "")), policy=policy)
    prs = Presentation(str(resolved))
    slides_out: list[dict[str, Any]] = []
    for idx, slide in enumerate(prs.slides, start=1):
        texts: list[str] = []
        tables: list[list[list[str]]] = []
        chart_count = 0
        image_count = 0
        for shape in slide.shapes:
            if getattr(shape, "has_text_frame", False) and shape.text_frame is not None:
                t = clean_output(shape.text_frame.text.strip(), vault)
                if t:
                    texts.append(t)
            if getattr(shape, "has_table", False):
                rows = [
                    [clean_output(cell.text.strip(), vault) for cell in row.cells]
                    for row in shape.table.rows
                ]
                tables.append(rows)
            if getattr(shape, "has_chart", False):
                chart_count += 1
            if shape.shape_type == 13:  # PICTURE
                image_count += 1
        notes_text = ""
        try:
            if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
                notes_text = clean_output(slide.notes_slide.notes_text_frame.text.strip(), vault)
        except Exception:
            pass
        slides_out.append(
            {
                "slide_index": idx,
                "title": texts[0] if texts else "",
                "texts": texts,
                "tables": tables,
                "chart_count": chart_count,
                "image_count": image_count,
                "notes": notes_text,
            }
        )
    return {
        "path": workspace_rel(workspace, resolved),
        "slide_count": len(prs.slides),
        "validation": validate_presentation_quality(prs),
        "slides": slides_out,
    }


def inspect_slide(
    workspace: Path,
    arguments: dict[str, Any],
    *,
    policy: SecurityPolicy | None = None,
    vault: SecretVault | None = None,
) -> dict[str, Any]:
    """Inspect detailed geometry, typography, text, tables, charts, and notes of one slide."""
    from pptx import Presentation

    resolved = resolve_doc_read_path(workspace, str(arguments.get("path", "")), policy=policy)
    slide_index = int(arguments.get("slide_index", 1) or 1)
    prs = Presentation(str(resolved))
    if slide_index < 1 or slide_index > len(prs.slides):
        raise IndexError(f"slide_index {slide_index} out of range (1..{len(prs.slides)}).")
    slide = prs.slides[slide_index - 1]
    shapes_info: list[dict[str, Any]] = []
    for s_idx, shape in enumerate(slide.shapes):
        info: dict[str, Any] = {
            "shape_index": s_idx,
            "name": shape.name,
            "left_in": round(shape.left / 914400, 2),
            "top_in": round(shape.top / 914400, 2),
            "width_in": round(shape.width / 914400, 2),
            "height_in": round(shape.height / 914400, 2),
            "has_table": bool(getattr(shape, "has_table", False)),
            "has_chart": bool(getattr(shape, "has_chart", False)),
        }
        if getattr(shape, "has_text_frame", False) and shape.text_frame is not None:
            info["text"] = clean_output(shape.text_frame.text.strip(), vault)
        shapes_info.append(info)
    notes_text = ""
    try:
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes_text = clean_output(slide.notes_slide.notes_text_frame.text.strip(), vault)
    except Exception:
        pass
    return {
        "path": workspace_rel(workspace, resolved),
        "slide_index": slide_index,
        "shape_count": len(shapes_info),
        "shapes": shapes_info,
        "notes": notes_text,
    }


def _resolve_pptx_target(
    workspace: Path, arguments: dict[str, Any], policy: SecurityPolicy | None
) -> tuple[Path, Path]:
    resolved = resolve_doc_read_path(workspace, str(arguments.get("path", "")), policy=policy)
    out_raw = str(arguments.get("output_path", "") or "").strip()
    overwrite = bool(arguments.get("overwrite", False))
    if out_raw:
        target = resolve_doc_write_path(
            workspace, out_raw, policy=policy, overwrite=overwrite, expected_ext=".pptx"
        )
    else:
        target = resolve_doc_write_path(
            workspace, str(arguments.get("path", "")), policy=policy, allow_existing=True, expected_ext=".pptx"
        )
    return resolved, target


def edit_slide(
    workspace: Path,
    arguments: dict[str, Any],
    *,
    policy: SecurityPolicy | None = None,
    vault: SecretVault | None = None,
) -> dict[str, Any]:
    """Modify text, title, replacements, or notes on an existing slide preserving formatting."""
    from pptx import Presentation

    resolved, target = _resolve_pptx_target(workspace, arguments, policy)
    slide_index = int(arguments.get("slide_index", 1) or 1)
    prs = Presentation(str(resolved))
    if slide_index < 1 or slide_index > len(prs.slides):
        raise IndexError(f"slide_index {slide_index} out of range (1..{len(prs.slides)}).")
    slide = prs.slides[slide_index - 1]

    changes = 0
    text_shapes = [
        s for s in slide.shapes if getattr(s, "has_text_frame", False) and s.text_frame is not None
    ]
    if arguments.get("title") is not None and text_shapes:
        tf = text_shapes[0].text_frame
        if tf.paragraphs:
            tf.paragraphs[0].text = str(arguments["title"])
        changes += 1
    if arguments.get("body") is not None and len(text_shapes) >= 2:
        tf = text_shapes[1].text_frame
        lines = str(arguments["body"]).splitlines()
        if tf.paragraphs:
            tf.paragraphs[0].text = lines[0] if lines else ""
            for extra in lines[1:]:
                p = tf.add_paragraph()
                p.text = extra
        changes += 1
    for rep in arguments.get("replacements") or []:
        if not isinstance(rep, dict):
            continue
        old, new = str(rep.get("old", "") or ""), str(rep.get("new", "") or "")
        if not old:
            continue
        for shape in text_shapes:
            for p in shape.text_frame.paragraphs:
                for run in p.runs:
                    if old in run.text:
                        run.text = run.text.replace(old, new)
                        changes += 1
                if old in p.text and not any(old in r.text for r in p.runs):
                    p.text = p.text.replace(old, new)
                    changes += 1
    if arguments.get("notes") is not None:
        slide.notes_slide.notes_text_frame.text = str(arguments["notes"])
        changes += 1

    validation = validate_presentation_quality(prs)
    atomic_save_via_callback(target, lambda tmp: prs.save(str(tmp)))
    return {
        "status": "updated",
        "source": workspace_rel(workspace, resolved),
        "path": workspace_rel(workspace, target),
        "slide_index": slide_index,
        "changes_applied": changes,
        "validation": validation,
    }


def add_slide(
    workspace: Path,
    arguments: dict[str, Any],
    *,
    policy: SecurityPolicy | None = None,
    vault: SecretVault | None = None,
) -> dict[str, Any]:
    """Append a cleanly designed slide to an existing PowerPoint presentation."""
    from pptx import Presentation

    resolved, target = _resolve_pptx_target(workspace, arguments, policy)
    theme_key = str(arguments.get("theme", "editorial_light") or "editorial_light").strip().lower()
    theme = SLIDE_THEMES.get(theme_key, SLIDE_THEMES["editorial_light"])
    prs = Presentation(str(resolved))
    new_index = len(prs.slides) + 1
    _render_structured_slide(prs, arguments, theme, slide_number=new_index)
    validation = validate_presentation_quality(prs)
    atomic_save_via_callback(target, lambda tmp: prs.save(str(tmp)))
    return {
        "status": "slide_added",
        "source": workspace_rel(workspace, resolved),
        "path": workspace_rel(workspace, target),
        "slide_index": new_index,
        "slide_count": len(prs.slides),
        "validation": validation,
    }


def delete_slide(
    workspace: Path,
    arguments: dict[str, Any],
    *,
    policy: SecurityPolicy | None = None,
    vault: SecretVault | None = None,
) -> dict[str, Any]:
    """Remove a slide by 1-based index from a PowerPoint presentation."""
    from pptx import Presentation

    resolved, target = _resolve_pptx_target(workspace, arguments, policy)
    slide_index = int(arguments.get("slide_index", 0) or 0)
    prs = Presentation(str(resolved))
    if slide_index < 1 or slide_index > len(prs.slides):
        raise IndexError(f"slide_index {slide_index} out of range (1..{len(prs.slides)}).")
    if len(prs.slides) <= 1:
        raise ValueError("Cannot delete the only remaining slide in a presentation.")

    xml_slides = prs.slides._sldIdLst
    sld_id = xml_slides[slide_index - 1]
    r_id = sld_id.rId
    prs.part.drop_rel(r_id)
    xml_slides.remove(sld_id)

    atomic_save_via_callback(target, lambda tmp: prs.save(str(tmp)))
    return {
        "status": "slide_deleted",
        "source": workspace_rel(workspace, resolved),
        "path": workspace_rel(workspace, target),
        "deleted_slide_index": slide_index,
        "slide_count": len(prs.slides),
    }


def add_slide_image(
    workspace: Path,
    arguments: dict[str, Any],
    *,
    policy: SecurityPolicy | None = None,
    vault: SecretVault | None = None,
) -> dict[str, Any]:
    """Embed a validated workspace image onto a slide preserving aspect ratio."""
    from pptx import Presentation
    from pptx.util import Inches

    resolved, target = _resolve_pptx_target(workspace, arguments, policy)
    img_path = resolve_doc_read_path(workspace, str(arguments.get("image_path", "")), policy=policy)
    slide_index = int(arguments.get("slide_index", 1) or 1)
    prs = Presentation(str(resolved))
    if slide_index < 1 or slide_index > len(prs.slides):
        raise IndexError(f"slide_index {slide_index} out of range (1..{len(prs.slides)}).")
    slide = prs.slides[slide_index - 1]

    left = Inches(float(arguments.get("left_inches", 7.2) or 7.2))
    top = Inches(float(arguments.get("top_inches", 1.7) or 1.7))
    width_val = arguments.get("width_inches")
    height_val = arguments.get("height_inches")
    kwargs: dict[str, Any] = {}
    if width_val is not None:
        kwargs["width"] = Inches(float(width_val))
    elif height_val is None:
        kwargs["width"] = Inches(5.2)
    if height_val is not None:
        kwargs["height"] = Inches(float(height_val))

    slide.shapes.add_picture(str(img_path), left, top, **kwargs)
    atomic_save_via_callback(target, lambda tmp: prs.save(str(tmp)))
    return {
        "status": "image_added",
        "source": workspace_rel(workspace, resolved),
        "path": workspace_rel(workspace, target),
        "slide_index": slide_index,
        "image": workspace_rel(workspace, img_path),
    }


def add_slide_chart(
    workspace: Path,
    arguments: dict[str, Any],
    *,
    policy: SecurityPolicy | None = None,
    vault: SecretVault | None = None,
) -> dict[str, Any]:
    """Add a native PowerPoint chart (column, bar, line, pie) onto a slide."""
    from pptx import Presentation
    from pptx.chart.data import CategoryChartData
    from pptx.enum.chart import XL_CHART_TYPE
    from pptx.util import Inches

    resolved, target = _resolve_pptx_target(workspace, arguments, policy)
    slide_index = int(arguments.get("slide_index", 1) or 1)
    prs = Presentation(str(resolved))
    if slide_index < 1 or slide_index > len(prs.slides):
        raise IndexError(f"slide_index {slide_index} out of range (1..{len(prs.slides)}).")
    slide = prs.slides[slide_index - 1]

    chart_map = {
        "column": XL_CHART_TYPE.COLUMN_CLUSTERED,
        "bar": XL_CHART_TYPE.BAR_CLUSTERED,
        "line": XL_CHART_TYPE.LINE_MARKERS,
        "pie": XL_CHART_TYPE.PIE,
    }
    ctype_key = str(arguments.get("chart_type", "column") or "column").strip().lower()
    chart_type = chart_map.get(ctype_key, XL_CHART_TYPE.COLUMN_CLUSTERED)

    categories = [str(c) for c in (arguments.get("categories") or [])]
    series_list = list(arguments.get("series") or [])
    if not categories or not series_list:
        raise ValueError("add_slide_chart requires non-empty 'categories' and 'series'.")

    chart_data = CategoryChartData()
    chart_data.categories = categories
    for s in series_list:
        if isinstance(s, dict):
            name = str(s.get("name", "Series"))
            values = [float(v) for v in (s.get("values") or [])]
            chart_data.add_series(name, values)

    left = Inches(float(arguments.get("left_inches", 0.9) or 0.9))
    top = Inches(float(arguments.get("top_inches", 1.8) or 1.8))
    width = Inches(float(arguments.get("width_inches", 11.4) or 11.4))
    height = Inches(float(arguments.get("height_inches", 4.8) or 4.8))

    graphic_frame = slide.shapes.add_chart(chart_type, left, top, width, height, chart_data)
    chart = graphic_frame.chart
    chart.has_legend = len(series_list) > 1 or ctype_key == "pie"
    chart_title = str(arguments.get("title", "") or "").strip()
    if chart_title:
        chart.has_title = True
        chart.chart_title.text_frame.text = chart_title

    atomic_save_via_callback(target, lambda tmp: prs.save(str(tmp)))
    return {
        "status": "chart_added",
        "source": workspace_rel(workspace, resolved),
        "path": workspace_rel(workspace, target),
        "slide_index": slide_index,
        "chart_type": ctype_key,
    }
