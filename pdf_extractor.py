"""
Universal PDF Extractor for AI Agents
=======================================
Robust, multi-strategy PDF parser that extracts ALL content — text, tables,
code blocks, images (with OCR), and diagrams — from any PDF, including
scanned documents. Output is a structured JSON payload tuned for AI consumption.

╔══════════════════════════════════════════════════════════════════════════╗
║  ELEMENT TYPES IN OUTPUT                                                 ║
╠══════════════════════════════════════════════════════════════════════════╣
║  metadata    Document-level info (title, author, page-count, etc.)       ║
║  text        Paragraphs and headings from native PDF text layer          ║
║  code_block  Monospace / pre-formatted code segments                     ║
║  table       Structured data: headers + rows + Markdown rendering        ║
║  image       Raster images embedded in the PDF (+ OCR text if enabled)   ║
║  diagram     Images classified as charts / flowcharts / schematics       ║
║  page_ocr    Full-page OCR result (scanned / image-only pages)           ║
╚══════════════════════════════════════════════════════════════════════════╝

╔══════════════════════════════════════════════════════════════════════════╗
║  OUTPUT SCHEMA                                                           ║
╠══════════════════════════════════════════════════════════════════════════╣
║  source           str   Filename                                         ║
║  total_pages      int   Page count from metadata                         ║
║  total_elements   int   Total extracted element count                    ║
║  stats            dict  Counts by type                                   ║
║  extraction_info  dict  Flags, libraries used, timestamp                 ║
║  elements[]             Array of elements in reading order               ║
║    ├─ id          str   "elem_NNNN" (sequential, reading-order)          ║
║    ├─ type        str   One of the types listed above                    ║
║    ├─ page_num    int   1-based (0 = document-level metadata)            ║
║    ├─ bbox        dict  {x0,y0,x1,y1} in PDF points, or null             ║
║    ├─ content     any   Type-specific payload (see below)                ║
║    ├─ confidence  float 0–1; reliability of the extraction               ║
║    └─ extra       dict  Method details, font info, etc.                  ║
╚══════════════════════════════════════════════════════════════════════════╝

  Table content:  {"headers": [...], "rows": [[...], ...], "markdown": "..."}
  Text content:   "string"
  Image content:  {"ocr_text": "string | null"}
  Metadata:       {"filename": ..., "title": ..., "author": ..., ...}

╔══════════════════════════════════════════════════════════════════════════╗
║  EXTRACTION STRATEGY STACK                                               ║
╠══════════════════════════════════════════════════════════════════════════╣
║  Metadata     → PyMuPDF  (falls back to pdfplumber info)                 ║
║  Text         → pdfplumber  (font-aware; detects headings + code)        ║
║  Tables       → pdfplumber  + camelot (lattice→stream, if available)     ║
║  Images+OCR   → PyMuPDF extract  + Tesseract per-image OCR               ║
║  Scanned pages→ pdf2image render  + Tesseract full-page OCR              ║
║  Mixed pages  → region-aware OCR  (optional, off by default)             ║
║                 Renders page, whites-out known text, OCRs the remainder. ║
║                 "auto": detects via lightweight image-block size check.  ║
╚══════════════════════════════════════════════════════════════════════════╝

╔════════════════════════════════════════════════════════════════════════════╗
║  DEPENDENCIES  (pip install …)                                             ║
╠════════════════════════════════════════════════════════════════════════════╣
║  REQUIRED                                                                  ║
║    pdfplumber          PDF text & table extraction                         ║
║    PyMuPDF             image extraction, metadata  (package: pymupdf)      ║
║    pdf2image           page rendering for full-page OCR                    ║
║    pytesseract         Tesseract Python wrapper                            ║
║    Pillow              image handling                                      ║
║    opencv-python       image pre-processing for better OCR accuracy        ║
║    numpy               array operations                                    ║
║  OPTIONAL                                                                  ║
║    camelot-py[cv]      high-precision lattice/stream table extraction      ║
║  SYSTEM (install separately)                                               ║
║    tesseract-ocr       brew install tesseract  /  apt install tesseract-ocr║
║    poppler             brew install poppler    /  apt install poppler-utils║
╚════════════════════════════════════════════════════════════════════════════╝

╔═══════════════════════════════════════════════════════════════════════════════╗
║  USAGE (library)                                                              ║
╠═══════════════════════════════════════════════════════════════════════════════╣
║  from pdf_extractor import PDFExtractor, extract_pdf, extract_directory       ║
║                                                                                ║
║  # Single file                                                                ║
║  result = PDFExtractor("report.pdf").extract()                                ║
║  result = extract_pdf("report.pdf", verify_numbers="always")                  ║
║                                                                                ║
║  # A directory of PDFs — streams one result dict per file                     ║
║  for result in extract_directory("./contracts", auto_correct_numbers=True):   ║
║      if "error" in result:                                                    ║
║          print("failed:", result["source"], result["error"])                  ║
║      else:                                                                    ║
║          print(result["source"], result["total_elements"])                    ║
║                                                                                ║
║  # Lean output for RAG ingestion — just content + digit-mismatch flags        ║
║  result = extract_pdf("report.pdf", output_mode="content")                    ║
║                                                                                ║
║  For the command-line tool, see pdf_extractor_cli.py (--help for options).    ║
╚═══════════════════════════════════════════════════════════════════════════════╝
"""

from __future__ import annotations

import io
import logging
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import pdfplumber
import pytesseract
from pdf2image import convert_from_path
from PIL import Image

# ── Optional dependencies — graceful degradation ────────────────────────────
try:
    import easyocr
    EASYOCR_AVAILABLE = True
    _easyocr_import_error: Exception | None = None
except Exception as exc:  # noqa: BLE001 — broad: torch/CUDA issues aren't always ImportError
    EASYOCR_AVAILABLE = False
    _easyocr_import_error = exc

# Tesseract uses 3-letter codes joined with "+" (e.g. "eng+fra"); EasyOCR
# takes a list of 2-letter codes (e.g. ["en", "fr"]). This mapping lets
# ocr_lang use the same Tesseract-style string regardless of which backend
# is active. Unmapped codes are passed through as-is — EasyOCR will raise
# its own clear error immediately if a code isn't one it supports.
_TESSERACT_TO_EASYOCR_LANG = {
    "eng": "en", "fra": "fr", "deu": "de", "spa": "es", "ita": "it",
    "por": "pt", "nld": "nl", "rus": "ru", "chi_sim": "ch_sim",
    "chi_tra": "ch_tra", "jpn": "ja", "kor": "ko", "ara": "ar",
}

# Empirically-grounded threshold: easyocr (PyTorch) was observed to OOM-kill
# a process at ~3.83GB peak RSS (3,927,616 kB, confirmed via dmesg) on a
# trivial single-page document in a ~3.9GB environment. Require meaningful
# headroom *above* that measured peak, not just above what "available"
# happens to read at start — the process's own footprint can exceed what
# looked available before it started allocating. Deliberately conservative:
# better to fall back unnecessarily on a borderline system than crash the
# whole process with no traceback.
EASYOCR_MIN_MEMORY_MB = 4608


def _available_memory_mb() -> float | None:
    """
    Best-effort available memory in MB, or None if it can't be determined
    (e.g. non-Linux, or neither source is readable).

    Tries cgroup v2 first (memory.max - memory.current), which reflects the
    actual container/process limit in most modern Docker/Kubernetes setups
    — closer to "what will really OOM-kill me" than host-level stats.
    Falls back to /proc/meminfo's MemAvailable otherwise.

    Not authoritative: some container runtimes don't virtualize these files
    to reflect the real limit, so this reduces OOM risk, it doesn't
    eliminate it. It's what caught the real OOM case found in testing, but
    treat it as a heuristic safety net, not a guarantee.
    """
    try:
        cgroup_max = Path("/sys/fs/cgroup/memory.max")
        cgroup_cur = Path("/sys/fs/cgroup/memory.current")
        if cgroup_max.exists() and cgroup_cur.exists():
            max_raw = cgroup_max.read_text().strip()
            if max_raw != "max":
                limit = int(max_raw)
                used  = int(cgroup_cur.read_text().strip())
                return (limit - used) / (1024 * 1024)
    except Exception:
        pass

    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024  # kB -> MB
    except Exception:
        pass

    return None

try:
    import fitz  # PyMuPDF
    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False

try:
    import camelot
    CAMELOT_AVAILABLE = True
    _camelot_import_error: Exception | None = None
except Exception as exc:  # noqa: BLE001 — broad on purpose: cv2/ghostscript
    # dependency failures inside camelot's own imports don't always surface
    # as ImportError (can be OSError, RuntimeError, etc. depending on what's
    # missing), so we catch broadly and keep the real exception for logging
    # instead of collapsing every failure into a generic "not installed".
    CAMELOT_AVAILABLE = False
    _camelot_import_error = exc


# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("pdf_extractor")


# ════════════════════════════════════════════════════════════════════════════
#  Data model
# ════════════════════════════════════════════════════════════════════════════

class ElementType(str, Enum):
    """All possible content types that can be extracted from a PDF."""
    METADATA  = "metadata"
    TEXT      = "text"
    CODE_BLOCK = "code_block"
    TABLE     = "table"
    IMAGE     = "image"
    DIAGRAM   = "diagram"
    PAGE_OCR  = "page_ocr"


@dataclass
class BoundingBox:
    """Position of an element in PDF-point coordinates (origin = bottom-left)."""
    x0: float
    y0: float
    x1: float
    y1: float

    def to_dict(self) -> dict[str, float]:
        return {"x0": self.x0, "y0": self.y0, "x1": self.x1, "y1": self.y1}


@dataclass
class Element:
    """A single extracted content chunk."""
    id: str
    type: ElementType
    page_num: int                        # 0 = document-level (metadata only)
    bbox: BoundingBox | None
    content: Any                         # type-specific; see module docstring
    confidence: float                    # 0–1
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "id":         self.id,
            "type":       self.type.value,
            "page_num":   self.page_num,
            "bbox":       self.bbox.to_dict() if self.bbox else None,
            "content":    self.content,
            "confidence": round(self.confidence, 4),
        }
        if self.extra:
            d["extra"] = self.extra
        return d


# ════════════════════════════════════════════════════════════════════════════
#  Classification constants & helpers
# ════════════════════════════════════════════════════════════════════════════

# Font name substrings that reliably indicate monospace / code fonts
_MONO_FONT_TOKENS: frozenset[str] = frozenset([
    "courier", "mono", "consolas", "inconsolata", "jetbrains",
    "fira", "source code", "roboto mono", "lucida console",
    "terminal", "dejavusansmono", "noto mono", "cascadia",
])

# OCR text patterns that suggest a diagram rather than a plain image
_DIAGRAM_TEXT_TOKENS: frozenset[str] = frozenset([
    "diagram", "flowchart", "schematic", "graph", "axis", "legend",
    "plot", "chart", "block diagram", "circuit", "uml", "sequence",
    "architecture", "network", "topology", "pipeline", "workflow",
    "\u2192", "\u2190", "\u2191", "\u2193",  # arrow characters
])


# Numeric tokens: digits with optional thousands separators / decimal point
_NUMBER_RE = re.compile(r"\d[\d,]*\.?\d*")


def _extract_numbers(text: str) -> list[str]:
    """
    Pull numeric tokens out of a text blob, normalised (commas stripped).

    Used to cross-check the native text layer against an independent OCR
    pass — this is what catches font/CMap corruption where a digit's
    character code is silently wrong (e.g. "200" extracted as "900") even
    though the page visually renders correctly and has full text coverage.
    """
    return [tok.replace(",", "") for tok in _NUMBER_RE.findall(text)]


def _is_mono_font(fontname: str) -> bool:
    """Return True if the font name suggests a monospace / code face."""
    fn = fontname.lower()
    return any(token in fn for token in _MONO_FONT_TOKENS)


def _looks_like_diagram(ocr_text: str) -> bool:
    """Return True if OCR text contains diagram-related vocabulary."""
    lower = ocr_text.lower()
    return any(token in lower for token in _DIAGRAM_TEXT_TOKENS)


def _table_to_markdown(headers: list[str], rows: list[list[str]]) -> str:
    """
    Render table data as a GitHub-flavoured Markdown table.
    Extremely useful for AI agents — LLMs read markdown tables natively.
    """
    if not headers:
        return ""
    n = len(headers)
    # Column widths: max of header length and widest cell in that column
    col_w = [max(1, len(str(h))) for h in headers]
    for row in rows:
        for i, cell in enumerate(row[:n]):
            col_w[i] = max(col_w[i], len(str(cell)))

    def fmt_row(cells: list[str]) -> str:
        parts = []
        for i in range(n):
            cell = str(cells[i]) if i < len(cells) else ""
            parts.append(cell.ljust(col_w[i]))
        return "| " + " | ".join(parts) + " |"

    separator = "|" + "|".join("-" * (w + 2) for w in col_w) + "|"
    lines = [fmt_row(headers), separator] + [fmt_row(r) for r in rows]
    return "\n".join(lines)


# ════════════════════════════════════════════════════════════════════════════
#  Main extractor
# ════════════════════════════════════════════════════════════════════════════

class PDFExtractor:
    """
    Multi-strategy PDF extractor optimised for downstream AI agent consumption.

    Instantiate with a PDF path, call .extract(), receive a JSON-ready dict.

    Parameters
    ----------
    pdf_path : str | Path
        Path to the PDF file.
    enable_ocr : bool
        Run Tesseract OCR on embedded images and scanned pages (default True).
    ocr_lang : str
        Tesseract language code(s), e.g. "eng", "eng+deu" (default "eng").
    use_camelot : bool
        Run camelot for high-precision table extraction (default True).
    extract_images : bool
        Extract and OCR embedded images via PyMuPDF (default True).
    full_page_ocr_threshold : float
        Pages whose text coverage falls below this ratio trigger full-page OCR.
        0.05 = 5% coverage.  Set to 0 to disable (default 0.05).
    image_dpi : int
        DPI for rendering pages to images for full-page OCR (default 300).
    password : str | None
        Decryption password for password-protected PDFs.
    verify_numbers : Literal["off", "auto", "always"]
        Cross-check numeric tokens in the native text layer against an
        independent OCR pass of the same page, to catch font/CMap encoding
        corruption (a digit's character code silently mapping to the wrong
        glyph — e.g. "200" extracted as "900" — even though the page has
        full text coverage and looks fine in a viewer). Default "auto":
        only pages whose native text contains at least one digit are
        checked. "always" checks every native-text page; "off" disables.
    auto_correct_numbers : bool
        When True, unambiguous single-number mismatches (exactly one
        unconfirmed native number, exactly one OCR-only candidate) are
        rewritten in-place using the OCR value, and flagged
        "auto_corrected" rather than "mismatch". Off by default — silently
        rewriting extracted text is a stronger claim than flagging it, so
        it's opt-in. Ambiguous mismatches (multiple candidates) are never
        auto-corrected regardless of this setting; they stay flagged.

        CAVEAT: this assumes OCR is the trustworthy side whenever the two
        disagree. That holds well for the case this was built for — a
        font/CMap encoding bug silently corrupting a digit in the text
        layer, where a quantity like "$200" becomes an implausible "$900".
        It does NOT hold universally: for identifiers with no plausibility
        signal (phone numbers, serial numbers, reference codes), a
        disagreement just as often means OCR misread small/blurry print,
        and "correcting" the text layer to match would silently replace a
        right answer with a wrong one. There's no way to algorithmically
        tell these two situations apart from a single-page comparison — if
        your documents lean heavily on such identifiers and accuracy there
        matters, review "auto_corrected" flags before trusting them blindly,
        or leave this off and only use the "mismatch" flag as a pointer to
        check manually.
    output_mode : Literal["full", "content"]
        "full" (default): the complete schema described in the module
        docstring — every element, bbox, confidence score, image metadata,
        and extraction_info.
        "content": a lean payload for feeding straight into a RAG/embedding
        pipeline — just {id, page_num, type, content} per text-bearing
        element (images with no OCR text are dropped entirely), plus a
        "flags" list on any element with a digit-verification mismatch or
        auto-correction. No bboxes, confidence scores, or metadata.
    ocr_backend : Literal["tesseract", "easyocr"]
        Which OCR engine to use everywhere OCR happens (scanned pages,
        embedded images, numeric verification). "tesseract" (default) is
        fast and has no extra download, but noticeably weaker on small or
        low-contrast print. "easyocr" is generally more accurate — a
        neural OCR model rather than Tesseract's classical pipeline — at
        the cost of a one-time model download (~100MB, cached after first
        use) and higher per-call latency, especially without a GPU. Falls
        back to "tesseract" with a warning if easyocr isn't installed.

        MEMORY WARNING: easyocr loads a full PyTorch runtime plus model
        weights, which has a dramatically higher memory footprint than
        Tesseract's lightweight C library — enough to OOM-kill the whole
        process in a memory-constrained environment (~4GB or less), even
        on a small, simple document. This isn't a hypothetical: it was
        observed directly in testing, on a single-page PDF, at ~3.8GB
        resident memory. Unlike slowness, an OOM kill can't be caught or
        degraded gracefully — the OS terminates the process outright. A
        pre-flight check (see ocr_backend_force) refuses to load easyocr
        and falls back to tesseract when available memory looks too low,
        rather than risking a silent crash — but that check is a heuristic,
        not a guarantee, so still avoid relying on "easyocr" by default in
        constrained containers or serverless functions.
    ocr_backend_force : bool
        When ocr_backend="easyocr", a pre-flight check estimates available
        memory and falls back to tesseract with a warning if it looks too
        low (< ~3GB) to safely load PyTorch + model weights, rather than
        risking an OOM kill. Set this to True to skip that check and force
        easyocr regardless — e.g. if you know your environment has enough
        memory but the check can't detect it (some container runtimes
        don't expose accurate limits through the files this check reads).
    """

    def __init__(
        self,
        pdf_path: str | Path,
        *,
        enable_ocr: bool = True,
        ocr_lang: str = "eng",
        use_camelot: bool = True,
        extract_images: bool = True,
        full_page_ocr_threshold: float = 0.05,
        image_dpi: int = 300,
        password: str | None = None,
        region_ocr: Literal["off", "auto", "always"] = "off",
        verify_numbers: Literal["off", "auto", "always"] = "auto",
        auto_correct_numbers: bool = False,
        output_mode: Literal["full", "content"] = "full",
        ocr_backend: Literal["tesseract", "easyocr"] = "tesseract",
        ocr_backend_force: bool = False,
    ) -> None:
        self.pdf_path = Path(pdf_path)
        if not self.pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {self.pdf_path}")

        self.enable_ocr               = enable_ocr
        self.ocr_lang                 = ocr_lang
        self.use_camelot              = use_camelot and CAMELOT_AVAILABLE
        self.extract_images           = extract_images and PYMUPDF_AVAILABLE
        self.full_page_ocr_threshold  = full_page_ocr_threshold
        self.image_dpi                = image_dpi
        self.password                 = password

        if region_ocr not in ("off", "auto", "always"):
            raise ValueError(f"region_ocr must be 'off', 'auto', or 'always'; got {region_ocr!r}")
        self.region_ocr = region_ocr

        if verify_numbers not in ("off", "auto", "always"):
            raise ValueError(f"verify_numbers must be 'off', 'auto', or 'always'; got {verify_numbers!r}")
        self.verify_numbers = verify_numbers
        self.auto_correct_numbers = auto_correct_numbers

        if output_mode not in ("full", "content"):
            raise ValueError(f"output_mode must be 'full' or 'content'; got {output_mode!r}")
        self.output_mode = output_mode

        # Set by _compute_body_font_size() during extract(), before any page
        # is classified — see that method for why this needs to be relative
        # rather than a fixed point size.
        self._body_font_size: float = 12.0

        if ocr_backend not in ("tesseract", "easyocr"):
            raise ValueError(f"ocr_backend must be 'tesseract' or 'easyocr'; got {ocr_backend!r}")
        self.ocr_backend = ocr_backend
        self.ocr_backend_force = ocr_backend_force
        self._easyocr_reader: Any = None  # created once below if ocr_backend == "easyocr"

        self._elements: list[Element] = []
        self._counter  = 0  # temporary ID counter before post-processing
        self._numeric_warnings: list[dict[str, Any]] = []

        # ── Runtime capability checks ──────────────────────────────────────
        if self.ocr_backend == "easyocr" and not EASYOCR_AVAILABLE:
            if _easyocr_import_error is not None:
                log.warning(
                    "ocr_backend='easyocr' requested but failed to import (%s: %s) — "
                    "falling back to tesseract.",
                    type(_easyocr_import_error).__name__, _easyocr_import_error,
                )
            else:
                log.warning("ocr_backend='easyocr' requested but easyocr isn't installed — "
                            "falling back to tesseract.")
            self.ocr_backend = "tesseract"

        if self.enable_ocr:
            if self.ocr_backend == "tesseract":
                try:
                    pytesseract.get_tesseract_version()
                except Exception:
                    log.warning("Tesseract binary not found — OCR disabled.")
                    self.enable_ocr = False
            elif self.ocr_backend == "easyocr":
                available = _available_memory_mb()
                if (
                    available is not None
                    and available < EASYOCR_MIN_MEMORY_MB
                    and not self.ocr_backend_force
                ):
                    log.warning(
                        "ocr_backend='easyocr' requested, but only ~%dMB memory appears "
                        "available (recommended: %dMB+) — this risks an OOM kill with no "
                        "traceback. Falling back to tesseract. Pass ocr_backend_force=True "
                        "to override this check if you're confident it's safe.",
                        available, EASYOCR_MIN_MEMORY_MB,
                    )
                    self.ocr_backend = "tesseract"
                    try:
                        pytesseract.get_tesseract_version()
                    except Exception:
                        log.warning("Tesseract binary not found — OCR disabled.")
                        self.enable_ocr = False
                else:
                    log.warning(
                        "ocr_backend='easyocr' uses PyTorch and has a much heavier memory "
                        "footprint than tesseract — this has been observed to OOM-kill the "
                        "process in memory-constrained environments (~4GB or less), even on "
                        "small documents. Make sure you have generous memory headroom."
                    )
                    try:
                        langs = [
                            _TESSERACT_TO_EASYOCR_LANG.get(code, code)
                            for code in self.ocr_lang.split("+")
                        ]
                        self._easyocr_reader = easyocr.Reader(langs, gpu=False, verbose=False)
                    except Exception as exc:
                        log.warning("Failed to initialize easyocr (%s) — OCR disabled.", exc)
                        self.enable_ocr = False

        if not PYMUPDF_AVAILABLE:
            log.warning("PyMuPDF not installed — metadata & image extraction limited.")

        if use_camelot and not CAMELOT_AVAILABLE:
            if _camelot_import_error is not None:
                log.warning(
                    "camelot requested but failed to import (%s: %s) — "
                    "skipping high-precision table pass. Run "
                    "`python3 -c \"import camelot\"` yourself to see the "
                    "full traceback.",
                    type(_camelot_import_error).__name__,
                    _camelot_import_error,
                )
            else:
                log.info("camelot-py not installed — skipping high-precision table pass.")

    # ════════════════════════════════════════════════════════════════════════
    #  Public API
    # ════════════════════════════════════════════════════════════════════════

    def extract(self) -> dict[str, Any]:
        """
        Run the full extraction pipeline.

        Returns a JSON-serialisable dict with keys:
          source, total_pages, total_elements, stats, extraction_info, elements
        """
        log.info("━━━  Starting extraction: %s  ━━━", self.pdf_path.name)

        # Stage 1 — Document metadata
        self._extract_metadata()

        # Stage 1b — Body-text font-size baseline (cheap pre-pass, no OCR) —
        # needed before any page is processed, so heading detection can use
        # a threshold relative to THIS document's own typography instead of
        # a fixed point size. See _compute_body_font_size for why.
        self._body_font_size = self._compute_body_font_size()
        log.info("  Body-text font-size baseline: %.1fpt", self._body_font_size)

        # Stage 2 (pre-pass) — Lightweight raster-page detection (no rendering, fast)
        raster_pages: set[int] = set()
        if self.region_ocr == "auto" and self.enable_ocr:
            raster_pages = self._detect_raster_pages()

        # Stage 2 — Page-level text, tables, and OCR
        with pdfplumber.open(self.pdf_path, password=self.password or "") as pdf:
            total_pages = len(pdf.pages)
            for page_num, page in enumerate(pdf.pages, start=1):
                log.info("  Page %d / %d", page_num, total_pages)
                coverage, raw_text = self._extract_text(page, page_num)
                self._extract_tables_basic(page, page_num)

                if self.enable_ocr and coverage < self.full_page_ocr_threshold:
                    log.info(
                        "    Text coverage %.1f%% < threshold %.0f%% → full-page OCR",
                        coverage * 100, self.full_page_ocr_threshold * 100,
                    )
                    self._extract_page_ocr(page_num)

                elif self._needs_region_ocr(page_num, coverage, raster_pages):
                    log.info("    Mixed raster+text page → region-aware OCR")
                    self._region_aware_ocr(page, page_num)

                if self._needs_numeric_verification(coverage, raw_text):
                    self._verify_page_numbers(page_num, raw_text)

        # Stage 3 — High-precision table re-extraction (camelot)
        if self.use_camelot:
            self._extract_tables_precise()

        # Stage 4 — Embedded image extraction + per-image OCR
        if self.extract_images:
            self._extract_images()

        # Stage 5 — Post-processing (dedup, sort, assign IDs)
        self._post_process()

        return self._build_output()

    # ════════════════════════════════════════════════════════════════════════
    #  Stage 1 — Metadata
    # ════════════════════════════════════════════════════════════════════════

    def _extract_metadata(self) -> None:
        info: dict[str, Any] = {"filename": self.pdf_path.name}

        if PYMUPDF_AVAILABLE:
            try:
                doc = fitz.open(self.pdf_path)
                if self.password:
                    doc.authenticate(self.password)
                m = doc.metadata or {}
                info.update({
                    "total_pages":        doc.page_count,
                    "title":              m.get("title",    "") or "",
                    "author":             m.get("author",   "") or "",
                    "subject":            m.get("subject",  "") or "",
                    "creator":            m.get("creator",  "") or "",
                    "producer":           m.get("producer", "") or "",
                    "creation_date":      m.get("creationDate", "") or "",
                    "modification_date":  m.get("modDate",     "") or "",
                    "is_encrypted":       doc.is_encrypted,
                    "pdf_version":        doc.pdf_version(),
                })
                doc.close()
            except Exception as exc:
                try:
                    doc = fitz.open(self.pdf_path)
                    info.update({
                        "total_pages": doc.page_count
                    })
                    doc.close()
                except Exception as exc:
                    log.warning("Failed to open the PDF at all:", exc)

                log.warning("Metadata extraction failed: %s", exc)

        self._append(ElementType.METADATA, page_num=0, content=info)

    # ════════════════════════════════════════════════════════════════════════
    #  Stage 2a — Text extraction (pdfplumber, font-aware)
    # ════════════════════════════════════════════════════════════════════════

    # Heading font size must exceed the document's own body-text baseline by
    # at least this ratio. See _compute_body_font_size for why a ratio
    # rather than a fixed point size.
    _HEADING_SIZE_RATIO = 1.25
    _HEADING_SIZE_FLOOR = 11.0  # sanity floor for documents with tiny body text

    def _compute_body_font_size(self) -> float:
        """
        Estimate this document's baseline body-text font size, via a quick
        pre-pass over every page's line-level font metadata (no OCR, no
        rendering — cheap relative to the main extraction pass).

        Why this matters: a fixed heading threshold (e.g. "font size >
        14pt") works for printed documents, where body text is usually
        10-12pt. It breaks down completely on presentation-style PDFs
        (PowerPoint exports) — confirmed in testing on a real lecture deck,
        where ordinary bullet text commonly renders at 16-24pt, clearing
        any reasonable fixed cutoff and causing ~10 lines per page to be
        misclassified as their own heading (445 "headings" across 44
        pages, when the deck actually has on the order of 44 real slide
        titles). Using the document's own most common font size as a
        baseline self-calibrates to either case — a 12pt-body print
        document and a 20pt-body slide deck both get handled correctly by
        the same relative rule.

        Returns a conservative fallback (12.0) if no usable font info is
        found (e.g. a fully-scanned document with no native text layer).
        """
        from collections import Counter
        sizes: Counter[float] = Counter()

        try:
            with pdfplumber.open(self.pdf_path, password=self.password or "") as pdf:
                for page in pdf.pages:
                    lines: list[dict] = []
                    for kwargs in ({"return_chars": True}, {}):
                        try:
                            lines = page.extract_text_lines(**kwargs) or []
                            break
                        except (TypeError, Exception):
                            pass
                    for line in lines:
                        chars = line.get("chars") or []
                        if not chars:
                            continue
                        size = chars[0].get("size")
                        if size:
                            sizes[round(float(size) * 2) / 2] += 1  # bucket to nearest 0.5pt
        except Exception as exc:
            log.debug("Body font-size pre-scan failed (%s); using fallback.", exc)
            return 12.0

        if not sizes:
            return 12.0
        return sizes.most_common(1)[0][0]

    def _extract_text(self, page: pdfplumber.page.Page, page_num: int) -> tuple[float, str]:
        """
        Extract text blocks from a single page using pdfplumber.

        Classifies lines into:
          • heading    — large font, short text
          • code_block — monospace font
          • paragraph  — everything else

        Returns (coverage, raw_text):
          coverage  — ratio (0–1) used to detect scanned/image-only pages.
                      A value near 0 means almost no native text → triggers OCR.
          raw_text  — the full native-text-layer string for this page, used
                      downstream for numeric cross-validation against OCR.
        """
        try:
            raw_text = page.extract_text() or ""
        except Exception:
            return 0.0, ""

        if not raw_text.strip():
            return 0.0, raw_text

        # Proxy coverage: characters per unit area (capped at 1.0)
        coverage = min(1.0, len(raw_text.strip()) / max(1.0, page.width * page.height / 500))

        # Try to get line-level font info — handle API differences across pdfplumber versions
        lines: list[dict] = []
        for kwargs in ({"return_chars": True}, {}):
            try:
                lines = page.extract_text_lines(**kwargs) or []
                break
            except (TypeError, Exception):
                pass

        if not lines:
            # Paragraph-only fallback (no font metadata available)
            for para in re.split(r"\n{2,}", raw_text):
                para = para.strip()
                if para:
                    self._append(ElementType.TEXT, page_num, content=para,
                                 extra={"block_type": "paragraph"})
            return coverage, raw_text

        # ── Group lines into logical blocks ────────────────────────────────
        pending: list[str] = []
        pending_bboxes: list[BoundingBox] = []
        pending_type = "paragraph"

        def flush() -> None:
            nonlocal pending, pending_bboxes, pending_type
            if not pending:
                return
            joined = "\n".join(pending)
            etype = ElementType.CODE_BLOCK if pending_type == "code" else ElementType.TEXT
            self._append(
                etype, page_num,
                bbox=self._merge_bboxes(pending_bboxes),
                content=joined,
                confidence=0.9 if pending_type == "code" else 1.0,
                extra={"block_type": pending_type},
            )
            pending.clear()
            pending_bboxes.clear()
            pending_type = "paragraph"

        for line in lines:
            text = line.get("text", "").strip()
            if not text:
                flush()
                continue

            chars = line.get("chars") or []
            first = chars[0] if chars else {}
            fontname  = str(first.get("fontname", "") or "")
            fontsize  = float(first.get("size",    12) or 12)
            line_bbox = self._bbox_from_line(line)

            # ── Classify this line ─────────────────────────────────────────
            if _is_mono_font(fontname):
                # Monospace → accumulate as code block
                if pending_type != "code":
                    flush()
                    pending_type = "code"
                pending.append(text)
                if line_bbox is not None:
                    pending_bboxes.append(line_bbox)

            elif (
                fontsize > max(self._body_font_size * self._HEADING_SIZE_RATIO, self._HEADING_SIZE_FLOOR)
                and len(text) < 150
            ):
                # Meaningfully larger than this document's own body-text
                # baseline, and short → heading (emit immediately, no
                # accumulation). Relative to self._body_font_size, not a
                # fixed point size — see _compute_body_font_size.
                flush()
                self._append(
                    ElementType.TEXT, page_num,
                    bbox=line_bbox,
                    content=text,
                    extra={"block_type": "heading", "font_size": round(fontsize, 1)},
                )

            else:
                # Regular paragraph text
                if pending_type == "code":
                    flush()
                pending.append(text)
                if line_bbox is not None:
                    pending_bboxes.append(line_bbox)

        flush()
        return coverage, raw_text

    # ════════════════════════════════════════════════════════════════════════
    #  Stage 2b — Tables (pdfplumber)
    # ════════════════════════════════════════════════════════════════════════

    def _extract_tables_basic(self, page: pdfplumber.page.Page, page_num: int) -> None:
        try:
            tables = page.extract_tables() or []
        except Exception as exc:
            log.debug("pdfplumber table error page %d: %s", page_num, exc)
            return

        for idx, raw in enumerate(tables):
            if not raw or len(raw) < 2:
                continue
            headers = [str(c or "").strip() for c in raw[0]]
            rows    = [[str(c or "").strip() for c in row] for row in raw[1:]]
            self._append(
                ElementType.TABLE, page_num,
                content={
                    "headers":  headers,
                    "rows":     rows,
                    "markdown": _table_to_markdown(headers, rows),
                },
                confidence=0.90,
                extra={"method": "pdfplumber", "table_index": idx},
            )

    # ════════════════════════════════════════════════════════════════════════
    #  Stage 2c — Full-page OCR (scanned / image-only pages)
    # ════════════════════════════════════════════════════════════════════════

    def _extract_page_ocr(self, page_num: int) -> None:
        try:
            render_kwargs: dict[str, Any] = {
                "dpi":        self.image_dpi,
                "first_page": page_num,
                "last_page":  page_num,
            }
            if self.password:
                render_kwargs["userpw"] = self.password

            rendered = convert_from_path(self.pdf_path, **render_kwargs)
            if not rendered:
                return

            text = self._run_ocr(rendered[0])
            if text:
                self._append(
                    ElementType.PAGE_OCR, page_num,
                    content=text,
                    confidence=0.70,
                    extra={"method": "full_page_ocr", "dpi": self.image_dpi},
                )
        except Exception as exc:
            log.warning("Full-page OCR failed (page %d): %s", page_num, exc)

    # ════════════════════════════════════════════════════════════════════════
    #  Stage 3 — High-precision tables (camelot)
    # ════════════════════════════════════════════════════════════════════════

    def _extract_tables_precise(self) -> None:
        """
        camelot tries 'lattice' (line-delimited tables) first, then 'stream'
        (whitespace-delimited). Results supersede pdfplumber tables on matching pages.
        """
        log.info("  Running camelot high-precision table pass …")
        tables = None
        flavor_used = None

        for flavor in ("lattice", "stream"):
            try:
                tables = camelot.read_pdf(str(self.pdf_path), pages="all", flavor=flavor)
                flavor_used = flavor
                break
            except Exception as exc:
                log.debug("  camelot %s failed: %s", flavor, exc)

        if tables is None:
            log.warning("  camelot: all flavors failed — keeping pdfplumber tables.")
            return

        log.info("  camelot found %d table(s) using %s flavor", len(tables), flavor_used)

        for idx, tbl in enumerate(tables):
            df = tbl.df
            if df.empty or len(df) < 2:
                continue

            headers = [str(v) for v in df.iloc[0].tolist()]
            rows    = [list(map(str, r)) for r in df.iloc[1:].values.tolist()]
            report  = tbl.parsing_report
            accuracy_pct = float(report.get("accuracy", 0))
            confidence   = max(accuracy_pct / 100.0, 0.80)

            self._append(
                ElementType.TABLE, tbl.page,
                content={
                    "headers":  headers,
                    "rows":     rows,
                    "markdown": _table_to_markdown(headers, rows),
                },
                confidence=confidence,
                extra={
                    "method":        "camelot",
                    "flavor":        flavor_used,
                    "table_index":   idx,
                    "accuracy_pct":  accuracy_pct,
                },
            )

    # ════════════════════════════════════════════════════════════════════════
    #  Stage 4 — Embedded image extraction (PyMuPDF + OCR)
    # ════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _bbox_intersection_area(a: BoundingBox, b: BoundingBox) -> float:
        x0, y0 = max(a.x0, b.x0), max(a.y0, b.y0)
        x1, y1 = min(a.x1, b.x1), min(a.y1, b.y1)
        return max(0.0, x1 - x0) * max(0.0, y1 - y0)

    def _overlaps_native_text(
        self, page_num: int, bbox: BoundingBox, threshold: float = 0.4,
    ) -> bool:
        """
        True if `bbox` (an embedded image's on-page position) is mostly
        covered by text pdfplumber already extracted natively on this page.

        Some PDFs — especially scans with an invisible text layer added on
        top — bake each line of the original page as its own small raster
        image *in addition to* a native text layer carrying the same words.
        OCR'ing those images just regenerates the same content with fresh
        OCR noise on top of it, duplicating (and degrading) what the native
        text layer already captured cleanly. Skipping OCR when an image's
        area is mostly covered by existing text avoids that duplication
        without touching genuinely standalone images (photos, diagrams,
        icons) — those don't overlap any text bbox at all, so they're
        unaffected.
        """
        image_area = (bbox.x1 - bbox.x0) * (bbox.y1 - bbox.y0)
        if image_area <= 0:
            return False

        covered = sum(
            self._bbox_intersection_area(bbox, el.bbox)
            for el in self._elements
            if el.page_num == page_num
            and el.type in (ElementType.TEXT, ElementType.CODE_BLOCK)
            and el.bbox is not None
        )
        return (covered / image_area) >= threshold

    def _extract_images(self) -> None:
        try:
            doc = fitz.open(self.pdf_path)
            if self.password:
                doc.authenticate(self.password)

            for page_num in range(1, doc.page_count + 1):
                page = doc[page_num - 1]

                for img_info in page.get_images(full=True):
                    xref = img_info[0]

                    try:
                        base = doc.extract_image(xref)
                        pil  = Image.open(io.BytesIO(base["image"])).convert("RGB")
                    except Exception:
                        continue

                    # Try to get the on-page bounding box
                    bbox: BoundingBox | None = None
                    try:
                        r    = page.get_image_bbox(img_info)
                        bbox = BoundingBox(r.x0, r.y0, r.x1, r.y1)
                    except Exception:
                        pass

                    # OCR the image — unless it's mostly covered by text
                    # already extracted natively on this page (see
                    # _overlaps_native_text for why that's worth skipping).
                    ocr_text: str | None = None
                    skipped_duplicate = False
                    if self.enable_ocr:
                        if bbox is not None and self._overlaps_native_text(page_num, bbox):
                            skipped_duplicate = True
                        else:
                            ocr_text = self._run_ocr(pil)

                    # Decide: generic image or diagram?
                    etype = (
                        ElementType.DIAGRAM
                        if ocr_text and _looks_like_diagram(ocr_text)
                        else ElementType.IMAGE
                    )

                    extra: dict[str, Any] = {
                        "xref":        xref,
                        "width_px":    pil.width,
                        "height_px":   pil.height,
                        "colorspace":  base.get("colorspace", ""),
                        "bit_depth":   base.get("bpc", ""),
                    }
                    if skipped_duplicate:
                        extra["skipped_ocr"] = "overlaps_native_text"

                    self._append(
                        etype, page_num,
                        bbox=bbox,
                        content={"ocr_text": ocr_text},
                        confidence=0.75 if ocr_text else 1.0,
                        extra=extra,
                    )

            doc.close()
        except Exception as exc:
            log.warning("Image extraction failed: %s", exc)

    # ════════════════════════════════════════════════════════════════════════
    #  Stage 4b — Mixed-page handling (region-aware OCR)
    # ════════════════════════════════════════════════════════════════════════

    def _detect_raster_pages(self) -> set[int]:
        """
        Lightweight PyMuPDF scan — NO page rendering, just parses the PDF stream.

        Flags pages that contain an image block covering > 35% of the page area.
        This reliably catches two problematic scenarios:

          Scenario A — background scan + text overlay:
            A scanned page where someone later added a native text layer.
            pdfplumber sees the overlay text; the underlying scan may hold
            additional content.

          Scenario B — partially rasterized pages:
            PDFs from certain generators that bake form backgrounds, watermarks,
            or figure panels into the page as a large image XObject, with
            additional native text elsewhere on the same page.

        Returns a set of 1-based page numbers to probe further.
        """
        flagged: set[int] = set()
        if not PYMUPDF_AVAILABLE:
            log.debug("PyMuPDF unavailable — raster-page detection skipped.")
            return flagged

        try:
            doc = fitz.open(self.pdf_path)
            if self.password:
                doc.authenticate(self.password)

            for i in range(doc.page_count):
                page     = doc[i]
                page_area = page.rect.width * page.rect.height
                if page_area <= 0:
                    continue

                # get_text("rawdict") is fast: parses the content stream,
                # no pixel rendering.  type==1 → image block.
                for block in page.get_text("rawdict").get("blocks", []):
                    if block.get("type") == 1:
                        x0, y0, x1, y1 = block["bbox"]
                        if (x1 - x0) * (y1 - y0) > 0.35 * page_area:
                            flagged.add(i + 1)  # convert to 1-based
                            break               # one large image is enough signal

            doc.close()

        except Exception as exc:
            log.warning("Raster-page detection failed: %s", exc)

        if flagged:
            log.info("  Auto-detected %d mixed raster+text page(s): %s",
                     len(flagged), sorted(flagged))
        return flagged

    def _needs_region_ocr(
        self,
        page_num: int,
        coverage: float,
        raster_pages: set[int],
    ) -> bool:
        """
        Return True if this page should receive a region-aware OCR pass.

        Guards:
          • OCR globally disabled → False
          • Coverage below full-page threshold → False (full-page OCR handles it)
          • region_ocr == "off" → False
          • region_ocr == "auto" → True only if page is in raster_pages
          • region_ocr == "always" → True for every page with native text
        """
        if not self.enable_ocr:
            return False
        if coverage < self.full_page_ocr_threshold:
            return False  # full-page OCR already handling this page
        if self.region_ocr == "always":
            return True
        if self.region_ocr == "auto":
            return page_num in raster_pages
        return False  # "off"

    def _region_aware_ocr(self, page: pdfplumber.page.Page, page_num: int) -> None:
        """
        Targeted OCR for mixed raster+text pages.

        Algorithm:
          1. Render the page to an image at 150 DPI (fast; enough for OCR).
          2. White-out every word bounding box already captured by pdfplumber —
             so Tesseract cannot re-read text we already have.
          3. OCR the masked image.
          4. Emit a PAGE_OCR element only when the result contains
             non-trivial new content (> 20 characters after stripping).

        Uses 150 DPI instead of self.image_dpi deliberately — this pass is
        about detecting extra content cheaply, not maximising OCR precision.
        Region OCR elements carry confidence=0.60 to signal they are
        secondary / supplementary findings.
        """
        _REGION_DPI  = 150
        _SCALE       = _REGION_DPI / 72.0  # PDF points → pixels at this DPI
        _MIN_CHARS   = 20                  # ignore trivial noise results

        try:
            # ── 1. Render page ─────────────────────────────────────────────
            render_kw: dict[str, Any] = {
                "dpi":        _REGION_DPI,
                "first_page": page_num,
                "last_page":  page_num,
            }
            if self.password:
                render_kw["userpw"] = self.password

            rendered = convert_from_path(self.pdf_path, **render_kw)
            if not rendered:
                return
            img_arr = np.array(rendered[0].convert("RGB"))

            # ── 2. White-out all native-text word bboxes ───────────────────
            # pdfplumber words: x0, x1 from left; top, bottom from page top
            words = page.extract_words() or []
            h, w  = img_arr.shape[:2]
            for word in words:
                px0 = max(0, int(word["x0"]     * _SCALE) - 2)
                py0 = max(0, int(word["top"]    * _SCALE) - 2)
                px1 = min(w, int(word["x1"]     * _SCALE) + 2)
                py1 = min(h, int(word["bottom"] * _SCALE) + 2)
                img_arr[py0:py1, px0:px1] = 255  # paint white

            # ── 3. OCR the masked remainder ────────────────────────────────
            text = self._run_ocr(Image.fromarray(img_arr))

            if text and len(text.strip()) > _MIN_CHARS:
                self._append(
                    ElementType.PAGE_OCR, page_num,
                    content=text.strip(),
                    confidence=0.60,
                    extra={"method": "region_ocr", "dpi": _REGION_DPI},
                )
                log.info(
                    "    region OCR recovered %d chars on page %d",
                    len(text.strip()), page_num,
                )

        except Exception as exc:
            log.debug("Region OCR failed (page %d): %s", page_num, exc)

    # ════════════════════════════════════════════════════════════════════════
    #  Stage 4c — Numeric cross-validation (text layer vs. independent OCR)
    # ════════════════════════════════════════════════════════════════════════

    def _needs_numeric_verification(self, coverage: float, raw_text: str) -> bool:
        """
        Return True if this page's native text should be cross-checked
        against an OCR pass for digit-accuracy.

        Guards:
          • OCR globally disabled, or verify_numbers == "off" → False
          • Coverage below full-page threshold → False (page already gets a
            full OCR pass instead; there's no separate text layer to check)
          • verify_numbers == "always" → True for every native-text page
          • verify_numbers == "auto"   → True only if raw_text has a digit
        """
        if not self.enable_ocr or self.verify_numbers == "off":
            return False
        if coverage < self.full_page_ocr_threshold:
            return False
        if self.verify_numbers == "always":
            return True
        return bool(_NUMBER_RE.search(raw_text))

    def _verify_page_numbers(self, page_num: int, raw_text: str) -> None:
        """
        Render the page and OCR it independently of the text-layer extraction,
        then compare which numeric tokens each method saw.

        Deliberately uses set membership rather than exact per-page counts:
        a repeated list marker like "(I)" appearing twice can make Tesseract
        report a duplicate value once instead of twice (or misread it as an
        unrelated digit), and comparing raw counts would flag that noise as
        a mismatch. What actually matters is "does OCR ever see this number
        on the page at all" — a value native extraction found that OCR
        *never* produced, anywhere, is the real signature of font/CMap
        corruption (e.g. a "2" glyph whose character code silently decodes
        as "9"). A visual OCR pass doesn't share that failure mode, so its
        absence is a strong signal the text-layer digit is unreliable.

        On mismatch: logs a warning, records details in
        self._numeric_warnings, and marks *only the elements on this page
        whose own content actually contains one of the unconfirmed
        numbers* with extra["digit_verification"] = "mismatch" (confidence
        capped at 0.5) — not every text-bearing element on the page. A page
        can have one bad number and a dozen unrelated paragraphs; flagging
        all of them would make the flag meaningless.
        """
        native_nums = _extract_numbers(raw_text)
        if not native_nums:
            return

        try:
            render_kwargs: dict[str, Any] = {
                "dpi":        self.image_dpi,
                "first_page": page_num,
                "last_page":  page_num,
            }
            if self.password:
                render_kwargs["userpw"] = self.password
            rendered = convert_from_path(self.pdf_path, **render_kwargs)
            if not rendered:
                return
            ocr_text = self._run_ocr(rendered[0]) or ""
        except Exception as exc:
            log.debug("Numeric verification render/OCR failed (page %d): %s", page_num, exc)
            return

        ocr_nums    = _extract_numbers(ocr_text)
        native_set  = set(native_nums)
        ocr_set     = set(ocr_nums)
        unconfirmed = native_set - ocr_set  # native numbers OCR never saw at all

        if not unconfirmed:
            return

        warning = {
            "page_num":       page_num,
            "native_numbers": sorted(native_set),
            "ocr_numbers":    sorted(ocr_set),
            "unconfirmed":    sorted(unconfirmed),
        }
        self._numeric_warnings.append(warning)
        log.warning(
            "    \u26a0 digit mismatch on page %d — text layer has %s, "
            "not confirmed by OCR (OCR saw: %s)",
            page_num, warning["unconfirmed"], sorted(ocr_set) or "none",
        )

        for el in self._elements:
            if el.page_num != page_num or el.type not in (
                ElementType.TEXT, ElementType.CODE_BLOCK, ElementType.TABLE,
            ):
                continue

            el_text = (
                el.content if isinstance(el.content, str)
                else el.content.get("markdown", "") if isinstance(el.content, dict)
                else ""
            )
            if any(num in el_text for num in unconfirmed):
                el.extra["digit_verification"] = "mismatch"
                el.confidence = min(el.confidence, 0.5)

        if self.auto_correct_numbers:
            self._try_auto_correct(page_num, unconfirmed, ocr_set)

    @staticmethod
    def _one_digit_off(a: str, b: str) -> bool:
        """
        True if a and b are the same length (2+ digits) and differ at
        exactly one position.

        The length >= 2 guard matters: for a single-digit number, "differs
        by exactly one digit" is true of *any* two different digits — it
        carries no discriminating power at all, so a lone "1" vs "4" would
        always look like a valid match regardless of whether it actually
        is one. That's not a hypothetical edge case — it fired for real in
        testing (a "1" got auto-corrected to "4" based on nothing but
        both being single digits). Multi-digit numbers don't have this
        problem: matching in a specific position, out of several, is a
        real signal.
        """
        return len(a) >= 2 and len(a) == len(b) and sum(c1 != c2 for c1, c2 in zip(a, b)) == 1

    def _try_auto_correct(
        self,
        page_num: int,
        unconfirmed: set[str],
        ocr_numbers: set[str],
    ) -> None:
        """
        Best-effort in-place correction — deliberately conservative.

        For each unconfirmed native number, look for an OCR-detected number
        that's a single-digit swap of it (same length, one position
        different — e.g. "900" vs "200"). Candidates are drawn from *all*
        numbers OCR saw on the page, not just ones absent from the native
        text — the correct value can legitimately appear elsewhere on the
        same page too (e.g. "$200" salary mentioned separately from a
        corrupted "$900" tax figure), so restricting to OCR-only numbers
        would miss exactly this case.

        A single-digit-swap match is a specific enough signal that it's
        almost certainly the same underlying number, one read correctly by
        OCR and one corrupted by the text layer's font/CMap. Unrelated OCR
        noise (like a stray "1" from a misread list marker) won't match
        unless it happens to be the same digit-length, so this stays safe
        even when a page has several unrelated leftover numbers.

        Only fires when exactly one such candidate exists for a given
        wrong value; anything ambiguous is left flagged rather than guessed.
        """
        for wrong in sorted(unconfirmed):
            candidates = [c for c in ocr_numbers if self._one_digit_off(wrong, c)]
            if len(candidates) != 1:
                continue  # no match, or ambiguous — leave it flagged, don't guess
            right = candidates[0]

            for el in self._elements:
                if (
                    el.page_num == page_num
                    and el.type == ElementType.TEXT
                    and isinstance(el.content, str)
                    and wrong in el.content
                ):
                    el.content = el.content.replace(wrong, right)
                    el.extra["digit_verification"] = "auto_corrected"
                    el.extra.setdefault("corrections", []).append(
                        {"from": wrong, "to": right}
                    )
                    el.confidence = max(el.confidence, 0.85)
                    log.info(
                        "    \u2713 auto-corrected page %d: %r → %r (elem %s)",
                        page_num, wrong, right, el.id,
                    )

    # ════════════════════════════════════════════════════════════════════════
    #  Stage 5 — Post-processing
    # ════════════════════════════════════════════════════════════════════════

    def _post_process(self) -> None:
        """
        1. Remove pdfplumber tables on pages where camelot produced results
           (camelot is more accurate for structured tables).
        2. Sort elements into reading order:
           metadata → page 1 top→bottom → page 2 … etc.
        3. Assign final sequential IDs ("elem_0001", "elem_0002", …).
        """
        # Pages where camelot produced at least one table — pdfplumber duplicates go away
        camelot_pages: set[int] = {
            el.page_num
            for el in self._elements
            if el.type == ElementType.TABLE and el.extra.get("method") == "camelot"
        }

        filtered = [
            el for el in self._elements
            if not (
                el.type == ElementType.TABLE
                and el.extra.get("method") == "pdfplumber"
                and el.page_num in camelot_pages
            )
        ]

        # Reading-order sort key: metadata first, then page↑ y0↑
        def sort_key(e: Element) -> tuple:
            if e.type == ElementType.METADATA:
                return (0, 0, 0.0)
            y = e.bbox.y0 if e.bbox else 9999.0
            return (1, e.page_num, y)

        filtered.sort(key=sort_key)

        for i, el in enumerate(filtered, start=1):
            el.id = f"elem_{i:04d}"

        self._elements = filtered

    # ════════════════════════════════════════════════════════════════════════
    #  Output assembly
    # ════════════════════════════════════════════════════════════════════════

    def _build_output(self) -> dict[str, Any]:
        """Assemble the final JSON-ready output dict, in whichever shape
        self.output_mode calls for."""
        if self.output_mode == "content":
            return self._build_output_content()
        return self._build_output_full()

    def _build_output_full(self) -> dict[str, Any]:
        """Assemble the complete output dict — every element, bbox,
        confidence score, and extraction_info (see module docstring)."""
        # Count by type
        stats: dict[str, int] = {}
        for el in self._elements:
            stats[el.type.value] = stats.get(el.type.value, 0) + 1

        # Pull total_pages from metadata element
        total_pages = 0
        for el in self._elements:
            if el.type == ElementType.METADATA and isinstance(el.content, dict):
                total_pages = int(el.content.get("total_pages", 0))
                break

        # Record which libraries actually contributed
        libs: list[str] = ["pdfplumber"]
        if PYMUPDF_AVAILABLE:
            libs.append("PyMuPDF")
        if self.enable_ocr:
            libs.append("pytesseract")
        if self.use_camelot:
            libs.append("camelot")

        return {
            "source":         self.pdf_path.name,
            "total_pages":    total_pages,
            "total_elements": len(self._elements),
            "stats":          stats,
            "extraction_info": {
                "ocr_enabled":      self.enable_ocr,
                "ocr_language":     self.ocr_lang,
                "ocr_backend":      self.ocr_backend,
                "camelot_used":     self.use_camelot,
                "images_extracted": self.extract_images,
                "image_dpi":        self.image_dpi,
                "region_ocr_mode":  self.region_ocr,
                "libraries":        libs,
                "timestamp":        datetime.now(timezone.utc).isoformat(),
                "verify_numbers_mode": self.verify_numbers,
                "pages_flagged_for_digit_mismatch": sorted(
                    {w["page_num"] for w in self._numeric_warnings}
                ),
            },
            "numeric_warnings": self._numeric_warnings,
            "elements": [el.to_dict() for el in self._elements],
        }

    def _build_output_content(self) -> dict[str, Any]:
        """
        Assemble the lean 'content' output: just each text-bearing element's
        content, plus a "flags" list for anything a digit-verification pass
        flagged or corrected. Skips metadata, bounding boxes, confidence
        scores, extraction_info, and any image with no OCR text — meant for
        feeding straight into a RAG/embedding pipeline without a separate
        stripping step.
        """
        total_pages = 0
        for el in self._elements:
            if el.type == ElementType.METADATA and isinstance(el.content, dict):
                total_pages = int(el.content.get("total_pages", 0))
                break

        elements: list[dict[str, Any]] = []
        for el in self._elements:
            text = self._element_text_for_content_mode(el)
            if text is None:
                continue  # nothing text-worthy here (e.g. an image with no OCR text)

            item: dict[str, Any] = {
                "id":       el.id,
                "page_num": el.page_num,
                "type":     el.type.value,
                "content":  text,
            }

            block_type = el.extra.get("block_type")
            if block_type is not None:
                item["block_type"] = block_type  # "heading" | "paragraph" | "code"
            if "font_size" in el.extra:
                item["font_size"] = el.extra["font_size"]  # headings only — useful for tiering

            digit_status = el.extra.get("digit_verification")
            if digit_status == "mismatch":
                item["flags"] = [{"type": "digit_mismatch", "status": "mismatch"}]
            elif digit_status == "auto_corrected":
                item["flags"] = [{
                    "type":        "digit_mismatch",
                    "status":      "auto_corrected",
                    "corrections": el.extra.get("corrections", []),
                }]

            elements.append(item)

        return {
            "source":      self.pdf_path.name,
            "total_pages": total_pages,
            "elements":    elements,
        }

    @staticmethod
    def _element_text_for_content_mode(el: Element) -> str | None:
        """
        Return the plain-text representation of an element for content-only
        output, or None if the element carries nothing text-worthy.

        TEXT/CODE_BLOCK/PAGE_OCR → their string content as-is.
        TABLE                    → the pre-rendered Markdown (one string,
                                    easiest to drop straight into a chunk).
        IMAGE/DIAGRAM            → OCR text if any was found, else skipped
                                    entirely (a null ocr_text is just noise
                                    in this mode).
        METADATA                 → always skipped (nothing to embed).
        """
        if el.type in (ElementType.TEXT, ElementType.CODE_BLOCK, ElementType.PAGE_OCR):
            return el.content if isinstance(el.content, str) and el.content.strip() else None
        if el.type == ElementType.TABLE and isinstance(el.content, dict):
            md = el.content.get("markdown")
            return md if md and md.strip() else None
        if el.type in (ElementType.IMAGE, ElementType.DIAGRAM) and isinstance(el.content, dict):
            ocr_text = el.content.get("ocr_text")
            return ocr_text if ocr_text and ocr_text.strip() else None
        return None

    # ════════════════════════════════════════════════════════════════════════
    #  Internal helpers
    # ════════════════════════════════════════════════════════════════════════

    def _append(
        self,
        etype:      ElementType,
        page_num:   int,
        *,
        bbox:       BoundingBox | None = None,
        content:    Any               = None,
        confidence: float             = 1.0,
        extra:      dict | None       = None,
    ) -> None:
        """Create and store a new Element with a temporary ID."""
        self._counter += 1
        self._elements.append(Element(
            id         = f"tmp_{self._counter:05d}",
            type       = etype,
            page_num   = page_num,
            bbox       = bbox,
            content    = content,
            confidence = confidence,
            extra      = extra or {},
        ))

    def _run_ocr(self, image: Image.Image) -> str | None:
        """
        Pre-process a PIL image and run OCR, using whichever backend
        self.ocr_backend selects.

        Tesseract pipeline: RGB → greyscale → Otsu binarisation → median
        denoise → pytesseract (this preprocessing is specific to
        Tesseract's classical pipeline; EasyOCR's neural model does its
        own internal preprocessing and works directly off the raw image).
        """
        try:
            if self.ocr_backend == "easyocr" and self._easyocr_reader is not None:
                arr    = np.array(image.convert("RGB"))
                pieces = self._easyocr_reader.readtext(arr, detail=0)
                text   = "\n".join(pieces).strip()
                return text or None

            arr       = np.array(image.convert("RGB"))
            grey      = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
            _, binary = cv2.threshold(grey, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            denoised  = cv2.medianBlur(binary, 3)
            text      = pytesseract.image_to_string(denoised, lang=self.ocr_lang).strip()
            return text or None
        except Exception as exc:
            log.debug("OCR error: %s", exc)
            return None

    @staticmethod
    def _bbox_from_line(line: dict) -> BoundingBox | None:
        """
        Extract a BoundingBox from a pdfplumber text-line dict.
        pdfplumber uses 'top'/'bottom' (not 'y0'/'y1'); handles both.
        """
        try:
            return BoundingBox(
                x0 = float(line["x0"]),
                y0 = float(line.get("top",    line.get("y0", 0))),
                x1 = float(line["x1"]),
                y1 = float(line.get("bottom", line.get("y1", 0))),
            )
        except (KeyError, TypeError, ValueError):
            return None

    @staticmethod
    def _merge_bboxes(boxes: list[BoundingBox]) -> BoundingBox | None:
        """
        Envelope bbox covering every box in `boxes` — used when several
        pdfplumber lines get merged into one paragraph/code-block element,
        so the resulting element still carries a real on-page position
        instead of losing it entirely. Without this, multi-line blocks
        (most of a page's actual text) would have bbox=None, which quietly
        breaks anything that reasons about element position — e.g. the
        image/text overlap check that skips redundant OCR.
        """
        if not boxes:
            return None
        return BoundingBox(
            x0 = min(b.x0 for b in boxes),
            y0 = min(b.y0 for b in boxes),
            x1 = max(b.x1 for b in boxes),
            y1 = max(b.y1 for b in boxes),
        )


# ════════════════════════════════════════════════════════════════════════════
#  Batch / directory helpers — library API, no CLI/argparse involved
# ════════════════════════════════════════════════════════════════════════════

def iter_pdf_paths(
    directory: str | Path,
    *,
    pattern: str = "*.pdf",
    recursive: bool = False,
) -> Iterator[Path]:
    """Yield PDF paths under `directory`, sorted for a deterministic order."""
    directory = Path(directory)
    if not directory.is_dir():
        raise NotADirectoryError(f"Not a directory: {directory}")
    globber = directory.rglob if recursive else directory.glob
    yield from sorted(globber(pattern))


def extract_pdf(pdf_path: str | Path, **extractor_kwargs: Any) -> dict[str, Any]:
    """Convenience one-liner: PDFExtractor(pdf_path, **kwargs).extract()."""
    return PDFExtractor(pdf_path, **extractor_kwargs).extract()


def extract_directory(
    directory: str | Path,
    *,
    pattern: str = "*.pdf",
    recursive: bool = False,
    on_error: Literal["continue", "raise"] = "continue",
    **extractor_kwargs: Any,
) -> Iterator[dict[str, Any]]:
    """
    Run PDFExtractor over every PDF under `directory`, yielding one result
    dict per file as it finishes — a generator, so callers can start
    writing/streaming results before the whole directory is done rather
    than waiting for everything to load into memory at once.

    Each yielded dict is either a normal extract() result with the file's
    full path added under "file_path", or — if extraction fails for that
    file and on_error="continue" (the default) — an error record:
        {"file_path": "...", "source": "<filename>", "error": "<message>"}
    so one bad PDF doesn't abort an entire batch. Pass on_error="raise" to
    stop immediately on the first failure instead.

    All keyword arguments are forwarded to PDFExtractor for every file,
    e.g.:
        for result in extract_directory(
            "./contracts", verify_numbers="always",
            auto_correct_numbers=True, output_mode="content",
        ):
            ...
    """
    for pdf_path in iter_pdf_paths(directory, pattern=pattern, recursive=recursive):
        try:
            result = extract_pdf(pdf_path, **extractor_kwargs)
            result["file_path"] = str(pdf_path)
            yield result
        except Exception as exc:
            log.error("Failed to extract %s: %s", pdf_path, exc)
            if on_error == "raise":
                raise
            yield {
                "file_path": str(pdf_path),
                "source":    pdf_path.name,
                "error":     str(exc),
            }


if __name__ == "__main__":
    print(
        "pdf_extractor.py is a library module — import it, e.g.:\n"
        "    from pdf_extractor import PDFExtractor, extract_directory\n"
        "For the command-line tool, run pdf_extractor_cli.py instead.",
        file=sys.stderr,
    )
    sys.exit(1)