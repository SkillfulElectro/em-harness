"""Pure-Python RTL/BiDi and Arabic/Persian contextual shaping for EM Harness TUI.

Design goals:
  - 100% Python standard library (zero external dependencies; preserves standalone binary).
  - Full Persian & Arabic contextual letter shaping (Isolated, Final, Initial, Medial)
    including Persian-specific letters (پ چ ژ گ ک ی ه ۀ), Lam-Alef ligatures (لا لأ لإ لآ),
    transparent diacritics/harakat, and ZWNJ (U+200C half-space) / ZWJ (U+200D).
  - UAX #9 compatible visual BiDi reordering for mixed Persian/Arabic + English + numbers,
    keeping Latin words, identifiers, URLs, and digits (both ASCII 0-9 and Persian ۰-۹)
    left-to-right while reversing RTL runs and mirroring paired brackets.
  - Markdown-aware formatter that preserves fenced code blocks, inline code spans, and
    Markdown syntax tokens without corrupting code or raw logical text used for Copy/LLM.
  - Bounded LRU caches with explicit ``clear_bidi_caches()`` hook for memory unloading.
"""

from __future__ import annotations

from functools import lru_cache
import re
from typing import Literal
import unicodedata

TextDirection = Literal["auto", "rtl", "ltr"]

ZWNJ = "\u200c"
ZWJ = "\u200d"
LRM = "\u200e"
RLM = "\u200f"

# Arabic / Persian letter contextual forms:
# codepoint -> (isolated, final, initial, medial)
# None means that form does not exist (e.g. right-joining-only letters have no initial/medial).
_ARABIC_SHAPES: dict[str, tuple[str, str | None, str | None, str | None]] = {
    "\u0621": ("\ufe80", None, None, None),  # HAMZA
    "\u0622": ("\ufe81", "\ufe82", None, None),  # ALEF WITH MADDA ABOVE
    "\u0623": ("\ufe83", "\ufe84", None, None),  # ALEF WITH HAMZA ABOVE
    "\u0624": ("\ufe85", "\ufe86", None, None),  # WAW WITH HAMZA ABOVE
    "\u0625": ("\ufe87", "\ufe88", None, None),  # ALEF WITH HAMZA BELOW
    "\u0626": ("\ufe89", "\ufe8a", "\ufe8b", "\ufe8c"),  # YEH WITH HAMZA ABOVE
    "\u0627": ("\ufe8d", "\ufe8e", None, None),  # ALEF
    "\u0628": ("\ufe8f", "\ufe90", "\ufe91", "\ufe92"),  # BEH
    "\u0629": ("\ufe93", "\ufe94", None, None),  # TEH MARBUTA
    "\u062a": ("\ufe95", "\ufe96", "\ufe97", "\ufe98"),  # TEH
    "\u062b": ("\ufe99", "\ufe9a", "\ufe9b", "\ufe9c"),  # THEH
    "\u062c": ("\ufe9d", "\ufe9e", "\ufe9f", "\ufea0"),  # JEEM
    "\u062d": ("\ufea1", "\ufea2", "\ufea3", "\ufea4"),  # HAH
    "\u062e": ("\ufea5", "\ufea6", "\ufea7", "\ufea8"),  # KHAH
    "\u062f": ("\ufea9", "\ufeaa", None, None),  # DAL
    "\u0630": ("\ufeab", "\ufeac", None, None),  # THAL
    "\u0631": ("\ufead", "\ufeae", None, None),  # REH
    "\u0632": ("\ufeaf", "\ufeb0", None, None),  # ZAIN
    "\u0633": ("\ufeb1", "\ufeb2", "\ufeb3", "\ufeb4"),  # SEEN
    "\u0634": ("\ufeb5", "\ufeb6", "\ufeb7", "\ufeb8"),  # SHEEN
    "\u0635": ("\ufeb9", "\ufeba", "\ufebb", "\ufebc"),  # SAD
    "\u0636": ("\ufebd", "\ufebe", "\ufebf", "\ufec0"),  # DAD
    "\u0637": ("\ufec1", "\ufec2", "\ufec3", "\ufec4"),  # TAH
    "\u0638": ("\ufec5", "\ufec6", "\ufec7", "\ufec8"),  # ZAH
    "\u0639": ("\ufec9", "\ufeca", "\ufecb", "\ufecc"),  # AIN
    "\u063a": ("\ufecd", "\ufece", "\ufecf", "\ufed0"),  # GHAIN
    "\u0640": ("\u0640", "\u0640", "\u0640", "\u0640"),  # TATWEEL (kashida)
    "\u0641": ("\ufed1", "\ufed2", "\ufed3", "\ufed4"),  # FEH
    "\u0642": ("\ufed5", "\ufed6", "\ufed7", "\ufed8"),  # QAF
    "\u0643": ("\ufed9", "\ufeda", "\ufedb", "\ufedc"),  # ARABIC KAF
    "\u0644": ("\ufedd", "\ufede", "\ufedf", "\ufee0"),  # LAM
    "\u0645": ("\ufee1", "\ufee2", "\ufee3", "\ufee4"),  # MEEM
    "\u0646": ("\ufee5", "\ufee6", "\ufee7", "\ufee8"),  # NOON
    "\u0647": ("\ufee9", "\ufeea", "\ufeeb", "\ufeec"),  # HEH
    "\u0648": ("\ufeed", "\ufeee", None, None),  # WAW
    "\u0649": ("\ufeef", "\ufef0", None, None),  # ALEF MAKSURA
    "\u064a": ("\ufef1", "\ufef2", "\ufef3", "\ufef4"),  # ARABIC YEH
    # Persian & extended Arabic letters (Presentation Forms-A)
    "\u0671": ("\ufb50", "\ufb51", None, None),  # ALEF WASLA
    "\u067e": ("\ufb56", "\ufb57", "\ufb58", "\ufb59"),  # PEH (پ)
    "\u0686": ("\ufb7a", "\ufb7b", "\ufb7c", "\ufb7d"),  # TCHEH (چ)
    "\u0698": ("\ufb8a", "\ufb8b", None, None),  # JEH (ژ)
    "\u06a9": ("\ufb8e", "\ufb8f", "\ufb90", "\ufb91"),  # KEHEH / Persian KAF (ک)
    "\u06af": ("\ufb92", "\ufb93", "\ufb94", "\ufb95"),  # GAF (گ)
    "\u06c0": ("\ufba4", "\ufba5", None, None),  # HEH WITH YEH ABOVE (ۀ)
    "\u06c1": ("\ufba6", "\ufba7", "\ufba8", "\ufba9"),  # HEH GOAL
    "\u06cc": ("\ufbfc", "\ufbfd", "\ufbfe", "\ufbff"),  # FARSI YEH (ی)
    "\u06d2": ("\ufbae", "\ufbaf", None, None),  # YEH BARREE
}

# Mandatory Lam + Alef ligatures -> (isolated, final)
_LAM_ALEF_LIGATURES: dict[str, tuple[str, str]] = {
    "\u0622": ("\ufef5", "\ufef6"),  # LAM + ALEF MADDA
    "\u0623": ("\ufef7", "\ufef8"),  # LAM + ALEF HAMZA ABOVE
    "\u0625": ("\ufef9", "\ufefa"),  # LAM + ALEF HAMZA BELOW
    "\u0627": ("\ufefb", "\ufefc"),  # LAM + ALEF
}

# Paired characters mirrored in RTL visual runs (UAX #9 Bidi_Mirrored subset)
_MIRROR_PAIRS: dict[str, str] = {
    "(": ")",
    ")": "(",
    "[": "]",
    "]": "[",
    "{": "}",
    "}": "{",
    "<": ">",
    ">": "<",
    "«": "»",
    "»": "«",
    "‹": "›",
    "›": "‹",
}

_INLINE_CODE_OR_URL_RE = re.compile(r"(`+[^`]*`+|https?://\S+)")
_MD_PREFIX_RE = re.compile(r"^(\s*(?:#{1,6}\s+|(?:[-*+]|\d+[.)])\s+|>\s+))(.*)$")
_FENCE_RE = re.compile(r"^\s*(?:```|~~~)")


def _is_transparent(ch: str) -> bool:
    """Return True for Arabic/Persian combining marks (harakat) that do not break joining."""
    code = ord(ch)
    if 0x064B <= code <= 0x065F or code == 0x0670 or 0x06D6 <= code <= 0x06ED:
        return True
    return unicodedata.category(ch) == "Mn"


def _connects_left(ch: str) -> bool:
    """Return True if ``ch`` can join to the following (leftward in RTL) letter."""
    if ch == ZWJ:
        return True
    forms = _ARABIC_SHAPES.get(ch)
    return forms is not None and forms[2] is not None


def _connects_right(ch: str) -> bool:
    """Return True if ``ch`` can join to the preceding (rightward in RTL) letter."""
    if ch == ZWJ:
        return True
    forms = _ARABIC_SHAPES.get(ch)
    return forms is not None and forms[1] is not None


def is_rtl_char(ch: str) -> bool:
    """Return True if ``ch`` has strong RTL directionality (Persian, Arabic, Hebrew, etc.)."""
    if not ch:
        return False
    bid = unicodedata.bidirectional(ch)
    return bid in ("R", "AL")


def contains_rtl(text: str) -> bool:
    """Return True if ``text`` contains any strong RTL character."""
    return any(is_rtl_char(ch) for ch in text)


def detect_paragraph_direction(text: str) -> Literal["rtl", "ltr"]:
    """Detect paragraph base direction using UAX #9 P2/P3 (first strong character)."""
    for ch in text:
        bid = unicodedata.bidirectional(ch)
        if bid in ("R", "AL"):
            return "rtl"
        if bid == "L":
            return "ltr"
    return "ltr"


def detect_text_direction(
    text: str,
    preference: TextDirection = "auto",
) -> Literal["rtl", "ltr"]:
    """Resolve effective direction ('rtl' or 'ltr') given user preference and text content."""
    if preference == "rtl":
        return "rtl"
    if preference == "ltr":
        return "ltr"
    # Auto: inspect non-code lines first; if any strong RTL appears before strong LTR, pick RTL.
    in_fence = False
    for raw_line in text.splitlines():
        if _FENCE_RE.match(raw_line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        stripped = raw_line.strip()
        if not stripped:
            continue
        # Strip inline code before sniffing natural-language direction
        prose = _INLINE_CODE_OR_URL_RE.sub(" ", stripped)
        for ch in prose:
            bid = unicodedata.bidirectional(ch)
            if bid in ("R", "AL"):
                return "rtl"
            if bid == "L":
                return "ltr"
    return "ltr"


@lru_cache(maxsize=256)
def shape_arabic_persian(text: str) -> str:
    """Convert logical Arabic/Persian Unicode letters into contextual presentation glyphs.

    Handles:
      - Dual-joining and right-joining Arabic & Persian letters (پ چ ژ گ ک ی ه ۀ).
      - Mandatory Lam-Alef ligatures (لا لأ لإ لآ).
      - ZWNJ (U+200C) as a clean joining breaker (removed after breaking join so terminals
        don't render tofu/spaces for Persian half-spaces like 'می‌خواهم').
      - Transparent combining diacritics without interrupting neighbor joining.
    """
    if not text or not any(ch in _ARABIC_SHAPES for ch in text):
        return text

    chars = list(text)
    n = len(chars)
    out: list[str] = []

    def _prev_non_transparent(idx: int) -> str | None:
        j = idx - 1
        while j >= 0:
            c = chars[j]
            if not _is_transparent(c):
                return c
            j -= 1
        return None

    def _next_non_transparent(idx: int) -> tuple[int, str] | None:
        j = idx + 1
        while j < n:
            c = chars[j]
            if not _is_transparent(c):
                return (j, c)
            j += 1
        return None

    i = 0
    while i < n:
        ch = chars[i]
        if ch == ZWNJ:
            # ZWNJ already broke joining between neighbors; omit zero-width glyph in TUI output
            # so fixed-width terminals do not miscalculate cell width.
            i += 1
            continue
        if ch == ZWJ:
            i += 1
            continue

        forms = _ARABIC_SHAPES.get(ch)
        if forms is None:
            out.append(ch)
            i += 1
            continue

        prev_ch = _prev_non_transparent(i)
        join_prev = prev_ch is not None and _connects_left(prev_ch) and _connects_right(ch)

        # Check mandatory Lam + Alef ligature
        if ch == "\u0644":
            nxt = _next_non_transparent(i)
            if nxt is not None and nxt[1] in _LAM_ALEF_LIGATURES:
                lig_iso, lig_fin = _LAM_ALEF_LIGATURES[nxt[1]]
                out.append(lig_fin if join_prev else lig_iso)
                # Preserve any transparent marks between Lam and Alef
                for k in range(i + 1, nxt[0]):
                    out.append(chars[k])
                i = nxt[0] + 1
                continue

        nxt = _next_non_transparent(i)
        next_ch = nxt[1] if nxt is not None else None
        join_next = next_ch is not None and _connects_left(ch) and _connects_right(next_ch)

        iso_f, fin_f, ini_f, med_f = forms
        if join_prev and join_next and med_f is not None:
            out.append(med_f)
        elif join_prev and fin_f is not None:
            out.append(fin_f)
        elif join_next and ini_f is not None:
            out.append(ini_f)
        else:
            out.append(iso_f)
        i += 1

    return "".join(out)


def _char_bidi_class(ch: str) -> str:
    """Classify a character into simplified UAX #9 run buckets: R, L, N (digits), or W (neutral/ws)."""
    if ch in (RLM,):
        return "R"
    if ch in (LRM,):
        return "L"
    bid = unicodedata.bidirectional(ch)
    if bid in ("R", "AL"):
        return "R"
    if bid == "L":
        return "L"
    if bid in ("EN", "AN"):
        return "N"
    if bid in ("ES", "ET", "CS"):
        return "NS"  # numeric separator / terminator (e.g. '.', ':', ',', '-', '/', '+')
    return "W"


@lru_cache(maxsize=256)
def reorder_bidi_line(
    line: str,
    *,
    base_dir: Literal["auto", "rtl", "ltr"] = "auto",
    shape_rtl: bool = True,
) -> str:
    """Shape and visually reorder a single line of text for terminal display.

    - Preserves pure-LTR lines untouched (fast path, zero overhead).
    - Supports pure Persian/Arabic, mixed Persian-English, and embedded digits/versions
      (e.g. 'نسخه 0.3.3 آماده است' or 'استفاده از Docker در اوبونتو').
    """
    if not line:
        return ""
    if not contains_rtl(line):
        return line

    resolved_base: Literal["rtl", "ltr"] = (
        detect_paragraph_direction(line) if base_dir == "auto" else base_dir
    )
    working = shape_arabic_persian(line) if shape_rtl else line

    # Step 1: Assign per-character classes
    classes = [_char_bidi_class(ch) for ch in working]
    n = len(working)

    # Resolve numeric separators ('.', ':', '-', '/', ',') flanked by digits so '0.3.3' stays one LTR run
    for i in range(n):
        if classes[i] == "NS":
            prev_c = classes[i - 1] if i > 0 else ""
            next_c = classes[i + 1] if i + 1 < n else ""
            if prev_c == "N" and next_c == "N":
                classes[i] = "N"
            elif prev_c == "L" and next_c in ("L", "N"):
                classes[i] = "L"
            else:
                classes[i] = "W"

    # Step 2: Resolve neutrals ('W') according to surrounding strong directions (UAX #9 N1/N2)
    base_strong = "R" if resolved_base == "rtl" else "L"
    effective: list[str] = list(classes)

    def _strong_for_neutral(cls: str) -> str:
        # In UAX #9 N1, numbers act as R inside RTL context and L inside LTR context unless flanked by L
        if cls in ("R", "L"):
            return cls
        if cls == "N":
            return "R" if resolved_base == "rtl" else "L"
        return ""

    i = 0
    while i < n:
        if effective[i] != "W":
            i += 1
            continue
        start = i
        while i < n and effective[i] == "W":
            i += 1
        end = i
        left_strong = base_strong
        for j in range(start - 1, -1, -1):
            s = _strong_for_neutral(effective[j])
            if s:
                left_strong = s
                break
        right_strong = base_strong
        for j in range(end, n):
            s = _strong_for_neutral(effective[j])
            if s:
                right_strong = s
                break
        fill = left_strong if left_strong == right_strong else base_strong
        for j in range(start, end):
            effective[j] = fill

    # Step 3: Assign embedding levels (UAX #9 I1/I2)
    #   base LTR (0): L -> 0, R -> 1, N -> 0 (or 2 inside R)
    #   base RTL (1): R -> 1, L -> 2, N -> 2
    levels: list[int] = []
    for idx, cls in enumerate(effective):
        orig = classes[idx]
        if resolved_base == "rtl":
            if orig == "N" or cls == "L":
                levels.append(2)
            else:
                levels.append(1)
        else:
            if cls == "R":
                levels.append(1)
            else:
                levels.append(0)

    # Step 4: Mirror paired punctuation at odd (RTL) levels
    chars = list(working)
    for idx, lvl in enumerate(levels):
        if lvl % 2 == 1 and chars[idx] in _MIRROR_PAIRS:
            chars[idx] = _MIRROR_PAIRS[chars[idx]]

    # Step 5: Reverse contiguous runs from max_level down to 1 (UAX #9 L2)
    max_level = max(levels) if levels else 0
    for target_lvl in range(max_level, 0, -1):
        idx = 0
        while idx < n:
            if levels[idx] >= target_lvl:
                start = idx
                while idx < n and levels[idx] >= target_lvl:
                    idx += 1
                chars[start:idx] = reversed(chars[start:idx])
                levels[start:idx] = reversed(levels[start:idx])
            else:
                idx += 1

    return "".join(chars)


def _format_prose_line_preserving_inline_code(
    line: str,
    *,
    base_dir: TextDirection = "auto",
    shape_rtl: bool = True,
) -> str:
    """Format a single Markdown prose line while keeping inline `code` and URLs verbatim."""
    if not contains_rtl(line):
        return line

    # Replace inline code spans and URLs with LTR placeholder tokens so their internal
    # characters are never reshaped, mirrored, or reversed, while still participating
    # as LTR islands in mixed Persian-English sentences.
    placeholders: list[tuple[str, str]] = []

    def _stash(match: re.Match[str]) -> str:
        token = f"EMCODE{len(placeholders)}X"
        placeholders.append((token, match.group(0)))
        return token

    protected = _INLINE_CODE_OR_URL_RE.sub(_stash, line)
    reordered = reorder_bidi_line(protected, base_dir=base_dir, shape_rtl=shape_rtl)
    for token, original in placeholders:
        reordered = reordered.replace(token, original)
    return reordered


def prepare_markdown_for_tui(
    text: str,
    *,
    direction: TextDirection = "auto",
    shape_rtl: bool = True,
) -> str:
    """Prepare Markdown prose for RTL/BiDi display in the Textual TUI.

    - Leaves fenced code blocks (``` / ~~~), inline `code`, and URLs completely untouched.
    - Preserves Markdown structural prefixes (# headings, - / * / 1. list items, > quotes)
      so Rich Markdown still parses headings, lists, and blockquotes cleanly.
    - Shapes Arabic/Persian text and applies BiDi visual ordering to natural-language lines.
    """
    if not text:
        return ""
    if not contains_rtl(text):
        return text

    out_lines: list[str] = []
    in_fence = False
    for raw_line in text.splitlines():
        if _FENCE_RE.match(raw_line):
            in_fence = not in_fence
            out_lines.append(raw_line)
            continue
        if in_fence or not contains_rtl(raw_line):
            out_lines.append(raw_line)
            continue

        # Handle Markdown table rows cell-by-cell so column pipes stay intact
        stripped = raw_line.strip()
        if stripped.startswith("|") and stripped.endswith("|") and raw_line.count("|") >= 2:
            # Skip table alignment separator row (e.g. | --- | ---: |)
            if re.fullmatch(r"[\s|:\-]+", stripped):
                out_lines.append(raw_line)
                continue
            cells = raw_line.split("|")
            shaped_cells = [
                cells[0],
                *[
                    (
                        " "
                        + _format_prose_line_preserving_inline_code(
                            c.strip(), base_dir=direction, shape_rtl=shape_rtl
                        )
                        + " "
                    )
                    if c.strip()
                    else c
                    for c in cells[1:-1]
                ],
                cells[-1],
            ]
            out_lines.append("|".join(shaped_cells))
            continue

        m = _MD_PREFIX_RE.match(raw_line)
        if m:
            prefix, rest = m.group(1), m.group(2)
            out_lines.append(
                prefix
                + _format_prose_line_preserving_inline_code(
                    rest, base_dir=direction, shape_rtl=shape_rtl
                )
            )
        else:
            out_lines.append(
                _format_prose_line_preserving_inline_code(
                    raw_line, base_dir=direction, shape_rtl=shape_rtl
                )
            )

    result = "\n".join(out_lines)
    if text.endswith("\n"):
        result += "\n"
    return result


def format_bidi_text(
    text: str,
    *,
    direction: TextDirection = "auto",
    shape_rtl: bool = True,
) -> str:
    """Format plain single-line or multi-line UI labels/notices/titles with RTL/BiDi support."""
    if not text or not contains_rtl(text):
        return text
    lines = text.splitlines()
    reordered = [
        reorder_bidi_line(ln, base_dir=direction, shape_rtl=shape_rtl) if contains_rtl(ln) else ln
        for ln in lines
    ]
    out = "\n".join(reordered)
    if text.endswith("\n"):
        out += "\n"
    return out


def clear_bidi_caches() -> bool:
    """Clear bounded BiDi/shaping LRU caches to reclaim memory when idle."""
    had_entries = (
        shape_arabic_persian.cache_info().currsize > 0
        or reorder_bidi_line.cache_info().currsize > 0
    )
    shape_arabic_persian.cache_clear()
    reorder_bidi_line.cache_clear()
    return had_entries


__all__ = [
    "LRM",
    "RLM",
    "TextDirection",
    "ZWJ",
    "ZWNJ",
    "clear_bidi_caches",
    "contains_rtl",
    "detect_paragraph_direction",
    "detect_text_direction",
    "format_bidi_text",
    "is_rtl_char",
    "prepare_markdown_for_tui",
    "reorder_bidi_line",
    "shape_arabic_persian",
]
