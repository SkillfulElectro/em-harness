"""Built-in local OCR engine (RapidOCR ONNX Runtime + optional Tesseract fallback).

Runs 100% locally without transmitting user documents to any external cloud service.
Returns structured text along with page numbers, bounding boxes, and confidence scores.
"""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

from em_harness.security.policy import SecurityPolicy
from em_harness.security.secrets import SecretVault
from em_harness.tools.documents.common import (
    clean_output,
    parse_page_selection,
    resolve_doc_read_path,
    workspace_rel,
)

_RAPID_OCR_INSTANCE: Any | None = None


def _get_rapid_ocr() -> Any:
    global _RAPID_OCR_INSTANCE
    if _RAPID_OCR_INSTANCE is None:
        from rapidocr_onnxruntime import RapidOCR

        _RAPID_OCR_INSTANCE = RapidOCR()
    return _RAPID_OCR_INSTANCE


def _normalize_bbox(raw_box: Any) -> list[list[float]]:
    if not isinstance(raw_box, (list, tuple)):
        return []
    out: list[list[float]] = []
    for pt in raw_box:
        if isinstance(pt, (list, tuple)) and len(pt) >= 2:
            out.append([round(float(pt[0]), 1), round(float(pt[1]), 1)])
    return out


def _run_tesseract_tsv(image_path: Path, lang: str) -> list[dict[str, Any]]:
    """Optional local Tesseract CLI fallback when user requests specific language packs."""
    tesseract_bin = shutil.which("tesseract")
    if not tesseract_bin:
        return []
    proc = subprocess.run(
        [tesseract_bin, str(image_path), "stdout", "-l", lang, "tsv"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return []
    blocks: list[dict[str, Any]] = []
    lines = proc.stdout.splitlines()
    for row in lines[1:]:
        cols = row.split("	")
        if len(cols) < 12:
            continue
        text = cols[11].strip()
        if not text:
            continue
        try:
            left, top, width, height = float(cols[6]), float(cols[7]), float(cols[8]), float(cols[9])
            conf = max(0.0, float(cols[10]) / 100.0)
        except ValueError:
            continue
        bbox = [
            [round(left, 1), round(top, 1)],
            [round(left + width, 1), round(top, 1)],
            [round(left + width, 1), round(top + height, 1)],
            [round(left, 1), round(top + height, 1)],
        ]
        blocks.append({"text": text, "confidence": round(conf, 3), "bbox": bbox})
    return blocks


def run_ocr_on_pil_image(
    pil_image: Any,
    *,
    languages: list[str] | None = None,
    min_confidence: float = 0.0,
    vault: SecretVault | None = None,
) -> dict[str, Any]:
    """Run local OCR on a PIL Image and return structured lines, bounding boxes, and text."""
    # Prefer local RapidOCR (ONNX Runtime, cross-platform, zero external binary needed)
    langs = [l.strip().lower() for l in (languages or []) if l and str(l).strip()]
    use_tesseract = bool(
        langs
        and not all(l in {"en", "eng", "zh", "ch", "chinese", "english", "auto"} for l in langs)
        and shutil.which("tesseract")
    )

    engine = "rapidocr-onnxruntime"
    items: list[dict[str, Any]] = []

    if use_tesseract:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            tmp_path = Path(tf.name)
        try:
            pil_image.save(tmp_path, format="PNG")
            tess_items = _run_tesseract_tsv(tmp_path, "+".join(langs))
            if tess_items:
                engine = "tesseract-local"
                for item in tess_items:
                    if item["confidence"] >= min_confidence:
                        item["text"] = clean_output(item["text"], vault)
                        items.append(item)
        finally:
            tmp_path.unlink(missing_ok=True)

    if not items:
        ocr = _get_rapid_ocr()
        rgb = pil_image.convert("RGB")
        result, _elapse = ocr(rgb)
        if result:
            for entry in result:
                if not isinstance(entry, (list, tuple)) or len(entry) < 3:
                    continue
                raw_box, raw_text, raw_score = entry[0], str(entry[1]), float(entry[2])
                if raw_score < min_confidence:
                    continue
                clean_txt = clean_output(raw_text, vault).strip()
                if not clean_txt:
                    continue
                items.append(
                    {
                        "text": clean_txt,
                        "confidence": round(raw_score, 4),
                        "bbox": _normalize_bbox(raw_box),
                    }
                )

    full_text = "\n".join(item["text"] for item in items)
    return {
        "engine": engine,
        "width": int(pil_image.width),
        "height": int(pil_image.height),
        "block_count": len(items),
        "text": full_text,
        "blocks": items,
    }


def ocr_image_file(
    workspace: Path,
    arguments: dict[str, Any],
    *,
    policy: SecurityPolicy | None = None,
    vault: SecretVault | None = None,
) -> dict[str, Any]:
    """Extract structured text + bounding boxes from a workspace image using local OCR."""
    from PIL import Image

    resolved = resolve_doc_read_path(workspace, str(arguments.get("path", "")), policy=policy)
    languages = arguments.get("languages")
    if isinstance(languages, str):
        languages = [s.strip() for s in languages.split(",") if s.strip()]
    min_conf = max(0.0, min(1.0, float(arguments.get("min_confidence", 0.0) or 0.0)))

    with Image.open(resolved) as img:
        ocr_data = run_ocr_on_pil_image(
            img,
            languages=languages if isinstance(languages, list) else None,
            min_confidence=min_conf,
            vault=vault,
        )
    return {
        "path": workspace_rel(workspace, resolved),
        "page": 1,
        **ocr_data,
    }


def ocr_pdf_file(
    workspace: Path,
    arguments: dict[str, Any],
    *,
    policy: SecurityPolicy | None = None,
    vault: SecretVault | None = None,
) -> dict[str, Any]:
    """Render PDF pages locally via pypdfium2 and run local OCR with page + bbox output."""
    import pypdfium2 as pdfium

    resolved = resolve_doc_read_path(workspace, str(arguments.get("path", "")), policy=policy)
    dpi = max(72, min(300, int(arguments.get("dpi", 150) or 150)))
    scale = dpi / 72.0
    min_conf = max(0.0, min(1.0, float(arguments.get("min_confidence", 0.0) or 0.0)))
    languages = arguments.get("languages")
    if isinstance(languages, str):
        languages = [s.strip() for s in languages.split(",") if s.strip()]

    pdf = pdfium.PdfDocument(str(resolved))
    try:
        total_pages = len(pdf)
        selected_pages = parse_page_selection(arguments.get("pages"), total_pages)
        # Bound pages per call to prevent runaway RAM usage
        selected_pages = selected_pages[:25]
        page_results: list[dict[str, Any]] = []
        all_text_parts: list[str] = []
        engine_used = "rapidocr-onnxruntime"
        for page_num in selected_pages:
            page = pdf[page_num - 1]
            bitmap = page.render(scale=scale)
            pil_img = bitmap.to_pil()
            try:
                res = run_ocr_on_pil_image(
                    pil_img,
                    languages=languages if isinstance(languages, list) else None,
                    min_confidence=min_conf,
                    vault=vault,
                )
            finally:
                pil_img.close()
                bitmap.close()
                page.close()
            engine_used = res["engine"]
            page_results.append({"page": page_num, **res})
            if res["text"]:
                all_text_parts.append(f"--- Page {page_num} ---\n{res['text']}")
    finally:
        pdf.close()

    return {
        "path": workspace_rel(workspace, resolved),
        "engine": engine_used,
        "dpi": dpi,
        "total_pages": total_pages,
        "pages_processed": selected_pages,
        "text": "\n\n".join(all_text_parts),
        "pages": page_results,
    }


def extract_scanned_document_text(
    workspace: Path,
    arguments: dict[str, Any],
    *,
    policy: SecurityPolicy | None = None,
    vault: SecretVault | None = None,
) -> dict[str, Any]:
    """Smart scanned-document text extractor for both images and scanned/hybrid PDFs."""
    resolved = resolve_doc_read_path(workspace, str(arguments.get("path", "")), policy=policy)
    ext = resolved.suffix.lower()
    if ext in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}:
        res = ocr_image_file(workspace, arguments, policy=policy, vault=vault)
        res["mode"] = "image_ocr"
        return res

    if ext != ".pdf":
        raise ValueError(
            f"extract_scanned_document_text supports images and PDFs, got '{ext or resolved.name}'."
        )

    force_ocr = bool(arguments.get("force_ocr", False))
    dpi = max(72, min(300, int(arguments.get("dpi", 150) or 150)))
    languages = arguments.get("languages")
    if isinstance(languages, str):
        languages = [s.strip() for s in languages.split(",") if s.strip()]
    min_conf = max(0.0, min(1.0, float(arguments.get("min_confidence", 0.0) or 0.0)))

    from pypdf import PdfReader
    import pypdfium2 as pdfium

    reader = PdfReader(str(resolved))
    total_pages = len(reader.pages)
    selected_pages = parse_page_selection(arguments.get("pages"), total_pages)[:25]

    pdf = pdfium.PdfDocument(str(resolved))
    pages_out: list[dict[str, Any]] = []
    combined: list[str] = []
    try:
        for pnum in selected_pages:
            native_txt = clean_output((reader.pages[pnum - 1].extract_text() or "").strip(), vault)
            if not force_ocr and len(native_txt) >= 30:
                pages_out.append(
                    {
                        "page": pnum,
                        "source": "pdf_text_layer",
                        "text": native_txt,
                        "blocks": [],
                    }
                )
                combined.append(f"--- Page {pnum} ---\n{native_txt}")
            else:
                page = pdf[pnum - 1]
                bitmap = page.render(scale=dpi / 72.0)
                pil_img = bitmap.to_pil()
                try:
                    ocr_res = run_ocr_on_pil_image(
                        pil_img,
                        languages=languages if isinstance(languages, list) else None,
                        min_confidence=min_conf,
                        vault=vault,
                    )
                finally:
                    pil_img.close()
                    bitmap.close()
                    page.close()
                pages_out.append(
                    {
                        "page": pnum,
                        "source": ocr_res["engine"],
                        "text": ocr_res["text"],
                        "blocks": ocr_res["blocks"],
                    }
                )
                if ocr_res["text"]:
                    combined.append(f"--- Page {pnum} (OCR) ---\n{ocr_res['text']}")
    finally:
        pdf.close()

    return {
        "path": workspace_rel(workspace, resolved),
        "mode": "hybrid_pdf_ocr",
        "total_pages": total_pages,
        "pages_processed": selected_pages,
        "text": "\n\n".join(combined),
        "pages": pages_out,
    }
