"""Built-in Documents, Presentations, Spreadsheets, PDF, and Local OCR Toolkit.

Provides all required document-agent tools directly inside EM Harness without any external
MCP server requirement, enforcing `${workspace}` confinement and overwrite/approval safety.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from em_harness.llm.base import ToolDefinition
from em_harness.security.policy import SecurityPolicy
from em_harness.security.secrets import SecretVault
from em_harness.tools.documents.excel import (
    create_workbook,
    edit_workbook,
    inspect_worksheet,
    read_workbook,
)
from em_harness.tools.documents.inspection import (
    extract_document_metadata,
    extract_document_text,
    extract_tables,
    inspect_document,
    list_document_pages,
)
from em_harness.tools.documents.ocr import (
    extract_scanned_document_text,
    ocr_image_file,
    ocr_pdf_file,
)
from em_harness.tools.documents.pdf_tools import (
    extract_pdf_tables,
    extract_pdf_text,
    read_pdf,
    render_pdf_pages,
)
from em_harness.tools.documents.powerpoint import (
    add_slide,
    add_slide_chart,
    add_slide_image,
    create_presentation,
    delete_slide,
    edit_slide,
    inspect_slide,
    read_presentation,
)
from em_harness.tools.documents.word import (
    add_docx_content,
    create_docx,
    edit_docx,
    read_docx,
)

DOCUMENT_READ_ONLY_TOOLS: frozenset[str] = frozenset(
    {
        "inspect_document",
        "extract_document_text",
        "extract_document_metadata",
        "extract_tables",
        "list_document_pages",
        "read_docx",
        "read_presentation",
        "inspect_slide",
        "read_workbook",
        "inspect_worksheet",
        "read_pdf",
        "extract_pdf_text",
        "extract_pdf_tables",
        "ocr_image",
        "ocr_pdf",
        "extract_scanned_document_text",
    }
)

DOCUMENT_WRITE_TOOLS: frozenset[str] = frozenset(
    {
        "create_docx",
        "edit_docx",
        "add_docx_content",
        "create_presentation",
        "edit_slide",
        "add_slide",
        "delete_slide",
        "add_slide_image",
        "add_slide_chart",
        "create_workbook",
        "edit_workbook",
        "render_pdf_pages",
    }
)

ALL_DOCUMENT_TOOLS: frozenset[str] = DOCUMENT_READ_ONLY_TOOLS | DOCUMENT_WRITE_TOOLS


def _path_schema(extra: dict[str, Any] | None = None, required: list[str] | None = None) -> dict[str, Any]:
    props: dict[str, Any] = {
        "path": {"type": "string", "description": "Workspace-relative path to the file."},
    }
    if extra:
        props.update(extra)
    return {
        "type": "object",
        "properties": props,
        "required": required if required is not None else ["path"],
    }


DOCUMENT_TOOL_DEFINITIONS: tuple[ToolDefinition, ...] = (
    # Document inspection
    ToolDefinition(
        name="inspect_document",
        description="Inspect structure, metadata, and preview of DOCX, PPTX, XLSX, PDF, Markdown, text, or image files.",
        input_schema=_path_schema(),
    ),
    ToolDefinition(
        name="extract_document_text",
        description="Extract clean text from DOCX, PPTX, XLSX, PDF (with local OCR fallback), Markdown, text, or image files.",
        input_schema=_path_schema(
            {
                "max_chars": {"type": "integer", "description": "Maximum characters to return (default 32000)."},
                "start_index": {"type": "integer", "description": "Character offset for pagination."},
                "ocr_fallback": {"type": "boolean", "description": "Run local OCR if PDF has no text layer (default true)."},
            }
        ),
    ),
    ToolDefinition(
        name="extract_document_metadata",
        description="Extract author, title, page/slide/sheet counts, and format metadata from a workspace document.",
        input_schema=_path_schema(),
    ),
    ToolDefinition(
        name="extract_tables",
        description="Extract structured tables from DOCX, PPTX, XLSX, or PDF files.",
        input_schema=_path_schema(
            {
                "pages": {"type": "string", "description": "Optional 1-based page range for PDFs (e.g. '1-3,5')."},
                "sheet_name": {"type": "string", "description": "Optional worksheet name for XLSX files."},
            }
        ),
    ),
    ToolDefinition(
        name="list_document_pages",
        description="List pages (PDF), slides (PPTX), worksheets (XLSX), or headings (DOCX/Markdown).",
        input_schema=_path_schema(),
    ),
    # Word
    ToolDefinition(
        name="create_docx",
        description="Create a professionally formatted Word (.docx) document inside ${workspace} without silently overwriting.",
        input_schema=_path_schema(
            {
                "title": {"type": "string"},
                "subtitle": {"type": "string"},
                "sections": {"type": "array", "items": {"type": "object"}},
                "blocks": {"type": "array", "items": {"type": "object"}},
                "tables": {"type": "array", "items": {"type": "object"}},
                "overwrite": {"type": "boolean", "description": "Must be true to overwrite an existing file."},
            }
        ),
    ),
    ToolDefinition(
        name="read_docx",
        description="Read paragraphs, headings, styles, metadata, and tables from a Word (.docx) document.",
        input_schema=_path_schema({"max_chars": {"type": "integer"}}),
    ),
    ToolDefinition(
        name="edit_docx",
        description="Edit an existing Word (.docx) document preserving run styles; supports staged output_path.",
        input_schema=_path_schema(
            {
                "replacements": {"type": "array", "items": {"type": "object"}},
                "update_paragraphs": {"type": "array", "items": {"type": "object"}},
                "output_path": {"type": "string", "description": "Optional staged output path to avoid overwriting source."},
                "overwrite": {"type": "boolean"},
            }
        ),
    ),
    ToolDefinition(
        name="add_docx_content",
        description="Append headings, paragraphs, bullet lists, or tables to an existing Word (.docx) file.",
        input_schema=_path_schema(
            {
                "blocks": {"type": "array", "items": {"type": "object"}},
                "heading": {"type": "string"},
                "text": {"type": "string"},
                "bullets": {"type": "array", "items": {"type": "string"}},
                "table": {"type": "object"},
                "output_path": {"type": "string"},
                "overwrite": {"type": "boolean"},
            }
        ),
    ),
    # PowerPoint
    ToolDefinition(
        name="create_presentation",
        description=(
            "Create a polished 16:9 PowerPoint (.pptx) presentation with curated high-contrast themes "
            "(executive_navy, editorial_light, slate_modern, emerald_clean) and automatic layout validation."
        ),
        input_schema=_path_schema(
            {
                "title": {"type": "string"},
                "subtitle": {"type": "string"},
                "theme": {"type": "string", "enum": ["executive_navy", "editorial_light", "slate_modern", "emerald_clean"]},
                "slides": {"type": "array", "items": {"type": "object"}},
                "overwrite": {"type": "boolean"},
            }
        ),
    ),
    ToolDefinition(
        name="read_presentation",
        description="Read all slides, titles, text, tables, notes, and layout validation warnings from a PPTX file.",
        input_schema=_path_schema(),
    ),
    ToolDefinition(
        name="inspect_slide",
        description="Inspect shape positions, bounds, text, tables, charts, and notes on a single 1-based slide.",
        input_schema=_path_schema({"slide_index": {"type": "integer"}}, required=["path", "slide_index"]),
    ),
    ToolDefinition(
        name="edit_slide",
        description="Edit title, body, text replacements, or speaker notes on an existing slide preserving formatting.",
        input_schema=_path_schema(
            {
                "slide_index": {"type": "integer"},
                "title": {"type": "string"},
                "body": {"type": "string"},
                "replacements": {"type": "array", "items": {"type": "object"}},
                "notes": {"type": "string"},
                "output_path": {"type": "string"},
                "overwrite": {"type": "boolean"},
            },
            required=["path", "slide_index"],
        ),
    ),
    ToolDefinition(
        name="add_slide",
        description="Append a cleanly laid-out slide (bullets, two_column, metrics, table, section) to a PPTX.",
        input_schema=_path_schema(
            {
                "layout": {"type": "string"},
                "title": {"type": "string"},
                "subtitle": {"type": "string"},
                "bullets": {"type": "array", "items": {"type": "string"}},
                "body": {"type": "string"},
                "columns": {"type": "array", "items": {"type": "object"}},
                "metrics": {"type": "array", "items": {"type": "object"}},
                "table": {"type": "object"},
                "notes": {"type": "string"},
                "theme": {"type": "string"},
                "output_path": {"type": "string"},
                "overwrite": {"type": "boolean"},
            }
        ),
    ),
    ToolDefinition(
        name="delete_slide",
        description="Delete a 1-based slide from a PowerPoint (.pptx) presentation.",
        input_schema=_path_schema(
            {
                "slide_index": {"type": "integer"},
                "output_path": {"type": "string"},
                "overwrite": {"type": "boolean"},
            },
            required=["path", "slide_index"],
        ),
    ),
    ToolDefinition(
        name="add_slide_image",
        description="Insert a workspace image onto a slide preserving aspect ratio.",
        input_schema=_path_schema(
            {
                "slide_index": {"type": "integer"},
                "image_path": {"type": "string"},
                "left_inches": {"type": "number"},
                "top_inches": {"type": "number"},
                "width_inches": {"type": "number"},
                "height_inches": {"type": "number"},
                "output_path": {"type": "string"},
                "overwrite": {"type": "boolean"},
            },
            required=["path", "slide_index", "image_path"],
        ),
    ),
    ToolDefinition(
        name="add_slide_chart",
        description="Insert a native PowerPoint chart (column, bar, line, pie) onto a slide.",
        input_schema=_path_schema(
            {
                "slide_index": {"type": "integer"},
                "chart_type": {"type": "string", "enum": ["column", "bar", "line", "pie"]},
                "categories": {"type": "array", "items": {"type": "string"}},
                "series": {"type": "array", "items": {"type": "object"}},
                "title": {"type": "string"},
                "left_inches": {"type": "number"},
                "top_inches": {"type": "number"},
                "width_inches": {"type": "number"},
                "height_inches": {"type": "number"},
                "output_path": {"type": "string"},
                "overwrite": {"type": "boolean"},
            },
            required=["path", "slide_index", "categories", "series"],
        ),
    ),
    # Excel
    ToolDefinition(
        name="create_workbook",
        description="Create a styled Excel (.xlsx) workbook with one or more worksheets and formulas.",
        input_schema=_path_schema(
            {
                "sheets": {"type": "array", "items": {"type": "object"}},
                "overwrite": {"type": "boolean"},
            }
        ),
    ),
    ToolDefinition(
        name="read_workbook",
        description="Read sheets and rows from an Excel (.xlsx) workbook.",
        input_schema=_path_schema(
            {
                "sheet_name": {"type": "string"},
                "max_rows": {"type": "integer"},
                "include_formulas": {"type": "boolean"},
            }
        ),
    ),
    ToolDefinition(
        name="edit_workbook",
        description="Edit cells, ranges, or worksheets in an existing Excel (.xlsx) workbook preserving formatting.",
        input_schema=_path_schema(
            {
                "operations": {"type": "array", "items": {"type": "object"}},
                "output_path": {"type": "string"},
                "overwrite": {"type": "boolean"},
            },
            required=["path", "operations"],
        ),
    ),
    ToolDefinition(
        name="inspect_worksheet",
        description="Inspect headers, dimensions, formulas, merged cells, and sample rows of a worksheet.",
        input_schema=_path_schema({"sheet_name": {"type": "string"}}),
    ),
    # PDF
    ToolDefinition(
        name="read_pdf",
        description="Read PDF metadata and page-by-page text; detects scanned pages needing OCR.",
        input_schema=_path_schema(
            {
                "pages": {"type": "string"},
                "start_page": {"type": "integer"},
                "end_page": {"type": "integer"},
                "max_chars": {"type": "integer"},
            }
        ),
    ),
    ToolDefinition(
        name="extract_pdf_text",
        description="Extract clean plain text from selected PDF pages.",
        input_schema=_path_schema({"pages": {"type": "string"}, "max_chars": {"type": "integer"}}),
    ),
    ToolDefinition(
        name="extract_pdf_tables",
        description="Extract structured tables from PDF pages.",
        input_schema=_path_schema({"pages": {"type": "string"}}),
    ),
    ToolDefinition(
        name="render_pdf_pages",
        description="Render PDF pages locally into PNG images inside a workspace output directory.",
        input_schema=_path_schema(
            {
                "output_dir": {"type": "string"},
                "pages": {"type": "string"},
                "dpi": {"type": "integer"},
                "overwrite": {"type": "boolean"},
            }
        ),
    ),
    # Local OCR
    ToolDefinition(
        name="ocr_image",
        description="Run local offline OCR on an image/screenshot returning structured text, bounding boxes, and confidence.",
        input_schema=_path_schema(
            {
                "languages": {"type": "array", "items": {"type": "string"}},
                "min_confidence": {"type": "number"},
            }
        ),
    ),
    ToolDefinition(
        name="ocr_pdf",
        description="Render PDF pages locally and run offline OCR returning page-level text and bounding boxes.",
        input_schema=_path_schema(
            {
                "pages": {"type": "string"},
                "dpi": {"type": "integer"},
                "languages": {"type": "array", "items": {"type": "string"}},
                "min_confidence": {"type": "number"},
            }
        ),
    ),
    ToolDefinition(
        name="extract_scanned_document_text",
        description="Extract text from scanned PDFs or images locally, combining PDF text layers with offline OCR automatically.",
        input_schema=_path_schema(
            {
                "pages": {"type": "string"},
                "dpi": {"type": "integer"},
                "languages": {"type": "array", "items": {"type": "string"}},
                "force_ocr": {"type": "boolean"},
                "min_confidence": {"type": "number"},
            }
        ),
    ),
)

_DISPATCH_MAP: dict[str, Callable[..., dict[str, Any]]] = {
    "inspect_document": inspect_document,
    "extract_document_text": extract_document_text,
    "extract_document_metadata": extract_document_metadata,
    "extract_tables": extract_tables,
    "list_document_pages": list_document_pages,
    "create_docx": create_docx,
    "read_docx": read_docx,
    "edit_docx": edit_docx,
    "add_docx_content": add_docx_content,
    "create_presentation": create_presentation,
    "read_presentation": read_presentation,
    "inspect_slide": inspect_slide,
    "edit_slide": edit_slide,
    "add_slide": add_slide,
    "delete_slide": delete_slide,
    "add_slide_image": add_slide_image,
    "add_slide_chart": add_slide_chart,
    "create_workbook": create_workbook,
    "read_workbook": read_workbook,
    "edit_workbook": edit_workbook,
    "inspect_worksheet": inspect_worksheet,
    "read_pdf": read_pdf,
    "extract_pdf_text": extract_pdf_text,
    "extract_pdf_tables": extract_pdf_tables,
    "render_pdf_pages": render_pdf_pages,
    "ocr_image": ocr_image_file,
    "ocr_pdf": ocr_pdf_file,
    "extract_scanned_document_text": extract_scanned_document_text,
}


class DocumentToolkit:
    """Workspace-confined built-in toolkit for documents, presentations, spreadsheets, PDFs & OCR."""

    def __init__(
        self,
        *,
        workspace: Path,
        policy: SecurityPolicy | None = None,
        vault: SecretVault | None = None,
    ) -> None:
        self.workspace = workspace.resolve()
        self.policy = policy
        self.vault = vault

    def set_workspace(self, workspace: Path) -> None:
        self.workspace = workspace.resolve()

    @property
    def tool_names(self) -> frozenset[str]:
        return ALL_DOCUMENT_TOOLS

    def get_tool_definitions(self) -> list[ToolDefinition]:
        return list(DOCUMENT_TOOL_DEFINITIONS)

    def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        handler = _DISPATCH_MAP.get(name)
        if handler is None:
            raise KeyError(f"Unknown document tool: {name!r}")
        return handler(
            self.workspace,
            arguments or {},
            policy=self.policy,
            vault=self.vault,
        )


__all__ = [
    "ALL_DOCUMENT_TOOLS",
    "DOCUMENT_READ_ONLY_TOOLS",
    "DOCUMENT_TOOL_DEFINITIONS",
    "DOCUMENT_WRITE_TOOLS",
    "DocumentToolkit",
]
