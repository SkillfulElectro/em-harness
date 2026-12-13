"""Offline tests for first-class file attachments, multimodal serialization, documents mode, and local OCR."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import pytest

from em_harness.attachments import (
    hydrate_attachment_binary,
    prepare_attachment,
)
from em_harness.history.store import ChatHistoryStore
from em_harness.llm.anthropic_compat import AnthropicCompatibleProvider
from em_harness.llm.base import Message
from em_harness.llm.gemini_compat import GeminiCompatibleProvider
from em_harness.llm.openai_compat import OpenAICompatibleProvider
from em_harness.modes.manager import ModeManager
from em_harness.security.approval import classify_tool_call, requires_user_approval
from em_harness.security.policy import IMMUTABLE_MODES, SecurityPolicy
from em_harness.security.secrets import SecretVault
from em_harness.tools.documents import (
    ALL_DOCUMENT_TOOLS,
    DOCUMENT_READ_ONLY_TOOLS,
    DOCUMENT_WRITE_TOOLS,
    DocumentToolkit,
)
from em_harness.tui.app import EMHarnessApp
from em_harness.tui.widgets import AttachmentChip
from em_harness.versioning.git_store import DulwichConfigStore


def _make_text_image(path: Path, text: str) -> None:
    """Create a crisp high-contrast synthetic PNG containing readable text for local OCR."""
    img = Image.new("RGB", (680, 140), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 44)
    except Exception:
        font = ImageFont.load_default()
    draw.text((28, 42), text, fill=(0, 0, 0), font=font)
    img.save(path, format="PNG")


def _make_scanned_pdf_from_image(image_path: Path, pdf_path: Path) -> None:
    """Create a genuine image-only (scanned) PDF with zero embedded text layer."""
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        rgb.save(pdf_path, "PDF", resolution=150.0)


def test_attachments_validation_multimodal_serialization_and_history_persistence(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    harness_home = tmp_path / ".em-harness"
    policy = SecurityPolicy(harness_home=harness_home)

    # Create sample workspace files of multiple types
    png_path = workspace / "chart.png"
    _make_text_image(png_path, "Q3 SALES 2026")
    csv_path = workspace / "data.csv"
    csv_path.write_text("region,revenue\nNA,1200\nEU,950\n", encoding="utf-8")
    pdf_path = workspace / "scan.pdf"
    _make_scanned_pdf_from_image(png_path, pdf_path)

    # 1. Valid attachments across image, text/CSV, and PDF
    img_att = prepare_attachment(workspace, "chart.png", policy=policy)
    csv_att = prepare_attachment(workspace, "data.csv", policy=policy)
    pdf_att = prepare_attachment(workspace, "scan.pdf", policy=policy)

    assert img_att.category == "image"
    assert img_att.media_type == "image/png"
    assert csv_att.category == "text"
    assert "region | revenue" in csv_att.extracted_text
    assert pdf_att.category == "pdf"

    # 2. Reject unsupported extension, oversized file, and path traversal
    bad_ext = workspace / "archive.bin"
    bad_ext.write_bytes(b"\x00\x01\x02")
    with pytest.raises(ValueError, match="Unsupported attachment format"):
        prepare_attachment(workspace, "archive.bin", policy=policy)

    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    with pytest.raises((PermissionError, ValueError)):
        prepare_attachment(workspace, "../outside.txt", policy=policy)

    big_txt = workspace / "huge.txt"
    big_txt.write_bytes(b"a" * 1024)
    with pytest.raises(ValueError, match="exceeds maximum allowed size"):
        prepare_attachment(workspace, "huge.txt", policy=policy, max_document_bytes=128)

    # 3. Hydrate binaries and verify provider-native multimodal payloads
    hydrate_attachment_binary(workspace, img_att, policy=policy)
    hydrate_attachment_binary(workspace, pdf_att, policy=policy)
    assert img_att.inline_b64 is not None
    assert pdf_att.inline_b64 is not None

    msg = Message(
        id="u_multi",
        role="user",
        content="Analyze the attached chart, CSV, and PDF.",
        attachments=[img_att, csv_att, pdf_att],
    )

    # OpenAI: image_url + text blocks
    oai = OpenAICompatibleProvider(base_url="https://api.openai.com/v1", model="gpt-4o", api_key="k")
    _, _, oai_payload = oai.build_request(system_prompt="sys", messages=[msg])
    oai_content = oai_payload["messages"][-1]["content"]
    assert isinstance(oai_content, list)
    assert any(part.get("type") == "image_url" for part in oai_content)
    assert any("region | revenue" in str(part.get("text", "")) for part in oai_content)

    # Anthropic: native image + native PDF document blocks
    anth = AnthropicCompatibleProvider(
        base_url="https://api.anthropic.com/v1", model="claude-sonnet-4", api_key="k"
    )
    _, _, anth_payload = anth.build_request(system_prompt="sys", messages=[msg])
    anth_content = anth_payload["messages"][-1]["content"]
    assert isinstance(anth_content, list)
    assert any(block.get("type") == "image" for block in anth_content)
    assert any(block.get("type") == "document" for block in anth_content)

    # Gemini: inlineData parts for both image and PDF
    gem = GeminiCompatibleProvider(
        base_url="https://generativelanguage.googleapis.com/v1beta",
        model="gemini-2.5-pro",
        api_key="k",
    )
    _, _, gem_payload = gem.build_request(system_prompt="sys", messages=[msg])
    gem_parts = gem_payload["contents"][-1]["parts"]
    inline_mimes = [p["inlineData"]["mimeType"] for p in gem_parts if "inlineData" in p]
    assert "image/png" in inline_mimes
    assert "application/pdf" in inline_mimes

    # 4. Persistence in JSONL saves metadata & file reference without bloating disk with base64
    store = ChatHistoryStore(harness_home)
    sid = store.create_session(mode="documents").session_id
    store.append_message(sid, msg, mode="documents")
    raw_jsonl = store._session_file(sid).read_text(encoding="utf-8")
    assert "inline_b64" not in raw_jsonl
    assert img_att.inline_b64 not in raw_jsonl

    reloaded = store.load_messages(sid)
    assert len(reloaded) == 1
    assert len(reloaded[0].attachments) == 3
    assert reloaded[0].attachments[0].name == "chart.png"
    assert reloaded[0].attachments[0].inline_b64 == ""


@pytest.mark.asyncio
async def test_tui_composer_attach_preview_and_remove(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "notes.md").write_text("# Spec\nDetails here.", encoding="utf-8")
    (workspace / "logo.png").write_bytes(b"")
    _make_text_image(workspace / "logo.png", "LOGO")

    app = EMHarnessApp(workspace=workspace, harness_home=harness_home)
    async with app.run_test(size=(140, 42)) as pilot:
        await pilot.pause()
        att1 = app.attach_file("notes.md")
        att2 = app.attach_file("logo.png")
        assert att1 is not None and att2 is not None
        await pilot.pause()

        chips = list(app.query(AttachmentChip))
        assert len(chips) == 2
        # Remove first chip via its remove button
        await pilot.click(chips[0].query_one(".att-chip-remove"))
        await pilot.pause()
        assert len(app._pending_attachments) == 1
        assert app._pending_attachments[0].name == "logo.png"


@pytest.mark.asyncio
async def test_documents_mode_security_immutability_and_approval_policies(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()
    vault = SecretVault(fallback_path=tmp_path / "vault.json", use_keyring=False)
    store = DulwichConfigStore(harness_home)
    manager = ModeManager(
        harness_home=harness_home, workspace=workspace, vault=vault, git_store=store
    )

    # Built-in immutable mode exists and is protected
    assert "documents" in IMMUTABLE_MODES
    mode_names = [m.name for m in manager.list_modes()]
    assert "documents" in mode_names

    # Customization mode cannot modify or delete 'documents'
    with pytest.raises(PermissionError):
        manager.policy.validate_target_mode_name("documents")
    with pytest.raises(PermissionError):
        manager.policy.assert_customization_target_allowed("documents", "system_prompt.md")

    # Switching into documents mode exposes all built-in document/OCR tools with ZERO MCP servers
    await manager.switch_mode("documents", user_approved=True)
    assert manager.active_mode.metadata.name == "documents"
    assert manager.active_mode.mcp_servers == {}
    tool_names = {t.name for t in manager.get_available_tools()}
    for required_tool in (
        "inspect_document",
        "create_docx",
        "create_presentation",
        "create_workbook",
        "read_pdf",
        "ocr_image",
        "ocr_pdf",
        "extract_scanned_document_text",
    ):
        assert required_tool in tool_names

    # Switching from documents -> customization preserves Hard Context Isolation (wipes conversation)
    manager.conversation.append(Message(id="x1", role="user", content="Confidential doc summary"))
    await manager.switch_mode("customization", user_approved=True)
    assert manager.conversation == []

    # Approval policy: read-only document/OCR tools are safe; write tools require approval
    for rtool in DOCUMENT_READ_ONLY_TOOLS:
        info = classify_tool_call(rtool, {"path": "a.pdf"})
        assert info.is_safe is True
        assert requires_user_approval("auto_safe", rtool, {"path": "a.pdf"})[0] is False
    for wtool in DOCUMENT_WRITE_TOOLS:
        info = classify_tool_call(wtool, {"path": "out.docx"})
        assert info.is_safe is False
        assert info.risk == "write"
        assert requires_user_approval("auto_safe", wtool, {"path": "out.docx"})[0] is True
    assert DOCUMENT_READ_ONLY_TOOLS | DOCUMENT_WRITE_TOOLS == ALL_DOCUMENT_TOOLS


def test_documents_toolkit_word_excel_powerpoint_pdf_and_inspection(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()
    policy = SecurityPolicy(harness_home=harness_home)
    tk = DocumentToolkit(workspace=workspace, policy=policy)

    # 1. Word (.docx): create, overwrite protection, read, add content, edit
    docx_res = tk.execute(
        "create_docx",
        {
            "path": "reports/summary.docx",
            "title": "Q4 Architecture Brief",
            "subtitle": "Executive Summary",
            "sections": [
                {
                    "heading": "Highlights",
                    "body": "Revenue reached $10M in Q4.",
                    "bullets": ["Latency dropped 40%", "Zero downtime migration"],
                    "table": {"headers": ["Region", "Growth"], "rows": [["NA", "22%"], ["EU", "18%"]]},
                }
            ],
        },
    )
    assert docx_res["status"] == "created"
    assert (workspace / "reports/summary.docx").exists()

    # Overwrite protection blocks silent overwrite unless overwrite=True
    with pytest.raises(FileExistsError):
        tk.execute("create_docx", {"path": "reports/summary.docx", "title": "Overwrite attempt"})

    read_docx = tk.execute("read_docx", {"path": "reports/summary.docx"})
    assert any("Q4 Architecture Brief" in p["text"] for p in read_docx["paragraphs"])
    assert len(read_docx["tables"]) == 1

    tk.execute(
        "add_docx_content",
        {"path": "reports/summary.docx", "in_place": True, "blocks": [{"type": "heading", "text": "Next Steps"}, {"type": "bullets", "items": ["Ship v2"]}]},
    )
    edit_res = tk.execute(
        "edit_docx",
        {"path": "reports/summary.docx", "in_place": True, "replacements": [{"find": "$10M", "replace": "$12M"}]},
    )
    assert edit_res["replacements_applied"] >= 1
    assert any("$12M" in p["text"] for p in tk.execute("read_docx", {"path": "reports/summary.docx"})["paragraphs"])

    # 2. Excel (.xlsx): create, formulas, read, inspect, edit
    xlsx_res = tk.execute(
        "create_workbook",
        {
            "path": "data/financials.xlsx",
            "sheets": [
                {
                    "name": "Revenue",
                    "headers": ["Quarter", "Amount"],
                    "rows": [["Q1", 100], ["Q2", 150], ["Total", "=SUM(B2:B3)"]],
                }
            ],
        },
    )
    assert xlsx_res["status"] == "created"
    wb_read = tk.execute("read_workbook", {"path": "data/financials.xlsx"})
    assert "Revenue" in wb_read["sheet_names"]
    ws_info = tk.execute("inspect_worksheet", {"path": "data/financials.xlsx", "sheet_name": "Revenue"})
    assert ws_info["formula_count"] == 1
    tk.execute(
        "edit_workbook",
        {
            "path": "data/financials.xlsx",
            "operations": [
                {"action": "set_cell", "sheet": "Revenue", "cell": "B2", "value": 200},
                {"action": "add_sheet", "name": "Summary", "headers": ["Metric", "Value"], "rows": [["Status", "OK"]]},
            ],
        },
    )
    assert len(tk.execute("read_workbook", {"path": "data/financials.xlsx"})["sheet_names"]) == 2

    # 3. PowerPoint (.pptx): create with theme, inspect, edit, add, image, chart, delete, quality audit
    img_path = workspace / "assets_chart.png"
    _make_text_image(img_path, "KPI 2026")
    pptx_res = tk.execute(
        "create_presentation",
        {
            "path": "decks/q4_deck.pptx",
            "title": "Q4 Operating Review",
            "subtitle": "Prepared by EM Harness Documents Agent",
            "theme": "executive_navy",
            "slides": [
                {
                    "layout": "bullets",
                    "title": "Key Achievements",
                    "bullets": ["Expanded enterprise adoption", "Improved cache hit rate to 82%"],
                    "notes": "Highlight enterprise retention.",
                },
                {
                    "layout": "table",
                    "title": "Regional Breakdown",
                    "table": {"headers": ["Region", "ARR"], "rows": [["NA", "$6M"], ["EMEA", "$4M"]]},
                },
            ],
        },
    )
    assert pptx_res["status"] == "created"
    assert pptx_res["slide_count"] == 3
    assert isinstance(pptx_res["validation"], dict)

    slide2 = tk.execute("inspect_slide", {"path": "decks/q4_deck.pptx", "slide_index": 2})
    assert any("Key Achievements" in s.get("text", "") for s in slide2["shapes"])
    tk.execute(
        "edit_slide",
        {"path": "decks/q4_deck.pptx", "in_place": True, "slide_index": 2, "title": "Q4 Strategic Highlights"},
    )
    tk.execute(
        "add_slide",
        {"path": "decks/q4_deck.pptx", "in_place": True, "layout": "section", "title": "Visual Appendix"},
    )
    tk.execute(
        "add_slide_image",
        {"path": "decks/q4_deck.pptx", "in_place": True, "slide_index": 4, "image_path": "assets_chart.png"},
    )
    tk.execute(
        "add_slide_chart",
        {
            "path": "decks/q4_deck.pptx",
            "in_place": True, "slide_index": 2,
            "chart_type": "column",
            "title": "Quarterly ARR",
            "categories": ["Q1", "Q2", "Q3", "Q4"],
            "series": [{"name": "ARR ($M)", "values": [5.2, 6.8, 8.4, 10.0]}],
        },
    )
    del_res = tk.execute("delete_slide", {"path": "decks/q4_deck.pptx", "in_place": True, "slide_index": 3})
    assert del_res["slide_count"] == 3

    deck_read = tk.execute("read_presentation", {"path": "decks/q4_deck.pptx"})
    assert deck_read["slide_count"] == 3
    assert any("Q4 Strategic Highlights" in " ".join(s.get("texts", [])) for s in deck_read["slides"])

    # 4. Universal inspection tools across formats + workspace sandbox rejection
    insp = tk.execute("inspect_document", {"path": "decks/q4_deck.pptx"})
    assert insp["format"] == "pptx"
    assert insp["slide_count"] == 3
    pages = tk.execute("list_document_pages", {"path": "reports/summary.docx"})
    assert pages["format"] == "docx"
    tables = tk.execute("extract_tables", {"path": "data/financials.xlsx"})
    assert len(tables["tables"]) == 2
    meta = tk.execute("extract_document_metadata", {"path": "reports/summary.docx"})
    assert meta["title"] == "Q4 Architecture Brief"

    with pytest.raises(PermissionError):
        tk.execute("read_docx", {"path": "../escape.docx"})


def test_local_offline_ocr_on_image_and_scanned_pdf(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()
    policy = SecurityPolicy(harness_home=harness_home)
    tk = DocumentToolkit(workspace=workspace, policy=policy)

    # 1. Local offline OCR on a generated PNG image
    img_path = workspace / "receipt.png"
    _make_text_image(img_path, "INVOICE TOTAL 2026")
    ocr_img_res = tk.execute("ocr_image", {"path": "receipt.png", "language": "en"})
    assert ocr_img_res["block_count"] >= 1
    assert ocr_img_res["engine"] in ("rapidocr-onnxruntime", "tesseract")
    assert "INVOICE" in ocr_img_res["text"].upper()
    assert "2026" in ocr_img_res["text"]
    assert len(ocr_img_res["blocks"]) >= 1
    first_line = ocr_img_res["blocks"][0]
    assert "bbox" in first_line and len(first_line["bbox"]) >= 4
    assert first_line["confidence"] > 0.5

    # 2. Local offline OCR on an image-only scanned PDF (zero embedded text layer)
    scanned_pdf = workspace / "scanned_invoice.pdf"
    _make_scanned_pdf_from_image(img_path, scanned_pdf)

    # Verify raw PDF text extraction sees empty text (truly scanned PDF)
    raw_pdf = tk.execute("extract_pdf_text", {"path": "scanned_invoice.pdf"})
    assert raw_pdf["text"].strip() == ""

    # Render PDF pages to PNG inside workspace
    rendered = tk.execute(
        "render_pdf_pages",
        {"path": "scanned_invoice.pdf", "output_dir": "rendered_pages", "dpi": 150},
    )
    assert len(rendered["rendered_pages"]) == 1
    assert (workspace / rendered["rendered_pages"][0]).exists()

    # ocr_pdf recovers the text locally offline with page number, bbox, and confidence
    ocr_pdf_res = tk.execute("ocr_pdf", {"path": "scanned_invoice.pdf", "language": "en"})
    assert ocr_pdf_res["total_pages"] == 1
    assert ocr_pdf_res["pages_processed"] == [1]
    assert "INVOICE" in ocr_pdf_res["text"].upper()
    assert "2026" in ocr_pdf_res["text"]
    assert ocr_pdf_res["pages"][0]["page"] == 1
    assert len(ocr_pdf_res["pages"][0]["blocks"]) >= 1

    # extract_scanned_document_text auto-detects low-text scanned PDF and uses local OCR
    auto_scan = tk.execute(
        "extract_scanned_document_text", {"path": "scanned_invoice.pdf", "language": "en"}
    )
    assert auto_scan["mode"] == "hybrid_pdf_ocr"
    assert "INVOICE" in auto_scan["text"].upper()
