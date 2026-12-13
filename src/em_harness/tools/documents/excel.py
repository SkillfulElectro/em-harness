"""Built-in Excel (.xlsx) creation, reading, editing, and worksheet inspection tools."""

from __future__ import annotations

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


def _style_header_row(ws: Any, col_count: int) -> None:
    from openpyxl.styles import Alignment, Font, PatternFill

    header_fill = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
    header_font = Font(name="Calibri", size=11, bold=True, color="F8FAFC")
    for col in range(1, col_count + 1):
        cell = ws.cell(row=1, column=col)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(vertical="center")


def _autofit_columns(ws: Any) -> None:
    from openpyxl.utils import get_column_letter

    for col_idx, column_cells in enumerate(ws.columns, start=1):
        max_len = 8
        for cell in column_cells[:200]:
            val = "" if cell.value is None else str(cell.value)
            max_len = max(max_len, min(50, len(val) + 3))
        ws.column_dimensions[get_column_letter(col_idx)].width = max_len


def create_workbook(
    workspace: Path,
    arguments: dict[str, Any],
    *,
    policy: SecurityPolicy | None = None,
    vault: SecretVault | None = None,
) -> dict[str, Any]:
    """Create a styled Excel (.xlsx) workbook with one or more worksheets."""
    import openpyxl

    raw_path = str(arguments.get("path", "") or "").strip()
    overwrite = bool(arguments.get("overwrite", False))
    target = resolve_doc_write_path(
        workspace, raw_path, policy=policy, overwrite=overwrite, expected_ext=".xlsx"
    )

    wb = openpyxl.Workbook()
    sheets_spec = list(arguments.get("sheets") or [])
    if not sheets_spec:
        sheets_spec = [{"name": "Sheet1", "headers": [], "rows": []}]

    first = True
    created_names: list[str] = []
    for spec in sheets_spec:
        if not isinstance(spec, dict):
            continue
        name = str(spec.get("name", "Sheet") or "Sheet").strip()[:31]
        ws = wb.active if first else wb.create_sheet(title=name)
        ws.title = name
        first = False
        created_names.append(ws.title)

        headers = list(spec.get("headers") or [])
        rows = list(spec.get("rows") or [])
        if headers:
            ws.append(headers)
            _style_header_row(ws, len(headers))
            ws.freeze_panes = "A2"
        for row in rows:
            ws.append(list(row))
        _autofit_columns(ws)

    atomic_save_via_callback(target, lambda tmp: wb.save(str(tmp)))
    return {
        "status": "created",
        "path": workspace_rel(workspace, target),
        "sheets": created_names,
    }


def read_workbook(
    workspace: Path,
    arguments: dict[str, Any],
    *,
    policy: SecurityPolicy | None = None,
    vault: SecretVault | None = None,
) -> dict[str, Any]:
    """Read sheets and rows from an Excel (.xlsx) workbook."""
    import openpyxl

    resolved = resolve_doc_read_path(workspace, str(arguments.get("path", "")), policy=policy)
    sheet_filter = str(arguments.get("sheet_name", "") or "").strip()
    max_rows = max(1, min(1000, int(arguments.get("max_rows", 100) or 100)))
    include_formulas = bool(arguments.get("include_formulas", False))

    wb = openpyxl.load_workbook(str(resolved), read_only=True, data_only=not include_formulas)
    try:
        names = [sheet_filter] if (sheet_filter and sheet_filter in wb.sheetnames) else list(wb.sheetnames)
        if sheet_filter and sheet_filter not in wb.sheetnames:
            raise KeyError(f"Worksheet '{sheet_filter}' not found. Available: {wb.sheetnames}")
        sheets_out: list[dict[str, Any]] = []
        for sname in names:
            ws = wb[sname]
            rows: list[list[Any]] = []
            truncated = False
            for r_idx, row in enumerate(ws.iter_rows(values_only=True)):
                if r_idx >= max_rows:
                    truncated = True
                    break
                cleaned = [
                    clean_output(v, vault) if isinstance(v, str) else v
                    for v in row
                ]
                rows.append(cleaned)
            sheets_out.append(
                {
                    "name": sname,
                    "max_row": ws.max_row,
                    "max_column": ws.max_column,
                    "truncated": truncated,
                    "rows": rows,
                }
            )
        return {
            "path": workspace_rel(workspace, resolved),
            "sheet_names": list(wb.sheetnames),
            "sheets": sheets_out,
        }
    finally:
        wb.close()


def inspect_worksheet(
    workspace: Path,
    arguments: dict[str, Any],
    *,
    policy: SecurityPolicy | None = None,
    vault: SecretVault | None = None,
) -> dict[str, Any]:
    """Inspect a worksheet's headers, dimensions, formulas, merged cells, and sample rows."""
    import openpyxl

    resolved = resolve_doc_read_path(workspace, str(arguments.get("path", "")), policy=policy)
    sheet_name = str(arguments.get("sheet_name", "") or "").strip()

    wb = openpyxl.load_workbook(str(resolved), data_only=False)
    try:
        if not sheet_name:
            ws = wb.active
        elif sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
        else:
            raise KeyError(f"Worksheet '{sheet_name}' not found. Available: {wb.sheetnames}")

        headers = [
            clean_output(str(cell.value), vault) if cell.value is not None else ""
            for cell in (next(ws.iter_rows(min_row=1, max_row=1), ()) if ws.max_row >= 1 else ())
        ]
        formula_cells: list[dict[str, str]] = []
        sample_rows: list[list[Any]] = []
        for r_idx, row in enumerate(ws.iter_rows(), start=1):
            if r_idx <= 10:
                sample_rows.append(
                    [clean_output(c.value, vault) if isinstance(c.value, str) else c.value for c in row]
                )
            for cell in row:
                if isinstance(cell.value, str) and cell.value.startswith("="):
                    formula_cells.append({"cell": cell.coordinate, "formula": clean_output(cell.value, vault)})
                    if len(formula_cells) >= 50:
                        break
        merged = [str(rng) for rng in ws.merged_cells.ranges]
        return {
            "path": workspace_rel(workspace, resolved),
            "sheet_name": ws.title,
            "max_row": ws.max_row,
            "max_column": ws.max_column,
            "headers": headers,
            "merged_ranges": merged,
            "formula_count": len(formula_cells),
            "formulas": formula_cells[:25],
            "sample_rows": sample_rows,
        }
    finally:
        wb.close()


def edit_workbook(
    workspace: Path,
    arguments: dict[str, Any],
    *,
    policy: SecurityPolicy | None = None,
    vault: SecretVault | None = None,
) -> dict[str, Any]:
    """Edit an existing Excel (.xlsx) workbook while preserving formatting and styles."""
    import openpyxl

    resolved = resolve_doc_read_path(workspace, str(arguments.get("path", "")), policy=policy)
    out_raw = str(arguments.get("output_path", "") or "").strip()
    overwrite = bool(arguments.get("overwrite", False))
    if out_raw:
        target = resolve_doc_write_path(
            workspace, out_raw, policy=policy, overwrite=overwrite, expected_ext=".xlsx"
        )
    else:
        target = resolve_doc_write_path(
            workspace, str(arguments.get("path", "")), policy=policy, allow_existing=True, expected_ext=".xlsx"
        )

    wb = openpyxl.load_workbook(str(resolved))
    ops_applied = 0
    try:
        for op in arguments.get("operations") or []:
            if not isinstance(op, dict):
                continue
            action = str(op.get("action", "") or "").strip().lower()
            sheet_name = str(op.get("sheet", "") or "").strip()
            if action == "add_sheet":
                new_name = str(op.get("name", "NewSheet") or "NewSheet").strip()[:31]
                ws = wb.create_sheet(title=new_name)
                if op.get("headers"):
                    ws.append(list(op["headers"]))
                    _style_header_row(ws, len(op["headers"]))
                for row in op.get("rows") or []:
                    ws.append(list(row))
                ops_applied += 1
            elif action == "delete_sheet":
                target_name = sheet_name or str(op.get("name", "") or "").strip()
                if target_name in wb.sheetnames and len(wb.sheetnames) > 1:
                    del wb[target_name]
                    ops_applied += 1
            elif action == "rename_sheet":
                old_name = sheet_name or str(op.get("old_name", "") or "").strip()
                new_name = str(op.get("new_name", "") or "").strip()[:31]
                if old_name in wb.sheetnames and new_name:
                    wb[old_name].title = new_name
                    ops_applied += 1
            elif action == "set_cell":
                ws = wb[sheet_name] if (sheet_name and sheet_name in wb.sheetnames) else wb.active
                coord = str(op.get("cell", "") or "").strip().upper()
                if coord:
                    ws[coord] = op.get("value")
                    ops_applied += 1
            elif action == "append_rows":
                ws = wb[sheet_name] if (sheet_name and sheet_name in wb.sheetnames) else wb.active
                for row in op.get("rows") or []:
                    ws.append(list(row))
                ops_applied += 1
            elif action == "set_range":
                ws = wb[sheet_name] if (sheet_name and sheet_name in wb.sheetnames) else wb.active
                start_row = max(1, int(op.get("start_row", 1) or 1))
                start_col = max(1, int(op.get("start_col", 1) or 1))
                for r_off, row in enumerate(op.get("values") or []):
                    for c_off, val in enumerate(row):
                        ws.cell(row=start_row + r_off, column=start_col + c_off, value=val)
                ops_applied += 1

        atomic_save_via_callback(target, lambda tmp: wb.save(str(tmp)))
        return {
            "status": "updated",
            "source": workspace_rel(workspace, resolved),
            "path": workspace_rel(workspace, target),
            "operations_applied": ops_applied,
            "sheets": list(wb.sheetnames),
        }
    finally:
        wb.close()
