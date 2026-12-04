#!/usr/bin/env python3
"""
pdf_sectionizer.py - detect section headers in PDFs and split them into sections.

Strategy (multi-signal, self-calibrating per document)
------------------------------------------------------
1. ANCHORS (near-ground-truth, when the PDF has them)
     a. embedded outline / bookmarks
     b. a printed Table of Contents, parsed and matched back to the body text
   Anchors are matched to real text lines, then their typographic "style" is
   learned for this specific document.
2. TYPOGRAPHY + LAYOUT scoring of every text line
     font size vs. body size, bold/italic/caps, numbering schemes (1.2.3, IV., A.1,
     Chapter 3), well-known heading words, whitespace above/below, isolation from
     paragraphs, sentence-likeness, length, alignment ...
3. NEGATIVE FILTERS
     running headers/footers (repeated across pages), page numbers, captions,
     table cells, list bullets, TOC pages, front-matter noise (authors, affiliations)
4. CONSISTENCY PASS
     styles that produce several confident headers become "learned styles" and
     borderline lines in the same style are promoted; multi-line headers are merged.
5. LEVELS from outline/TOC depth, numbering depth and style ranking.

Usage
-----
    python pdf_sectionizer.py file.pdf                  # tree view
    python pdf_sectionizer.py file.pdf -f json -o out.json
    python pdf_sectionizer.py file.pdf --explain        # show why each header won
    python pdf_sectionizer.py file.pdf --eval truth.json   # precision / recall / F1

    from pdf_sectionizer import sectionize_pdf
    result = sectionize_pdf("file.pdf")
    for h in result.headers: print(h.level, h.page, h.text)

    # scanned PDFs / no font info: let a vision model transcribe, then sectionize
    from pdf_sectionizer import sectionize_with_vlm, sectionize_records, VISION_PROMPT
    res = sectionize_with_vlm("scan.pdf", my_vlm_fn)       # my_vlm_fn(png_bytes, prompt, page_no) -> str
    res = sectionize_records(list_of_line_dicts)           # or feed your own per-line records

Requires: pip install pymupdf
Limits: PDF mode needs a text layer; for scans use the vision-model / records mode (see RECORD_SCHEMA).
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Optional

try:
    import pymupdf as fitz  # modern name
except ImportError:  # pragma: no cover
    try:
        import fitz  # type: ignore
    except ImportError:
        sys.exit("PyMuPDF is required:  pip install pymupdf")

# PyMuPDF >= 2.0 hooks an optional neural layout model (pymupdf_layout) into every text/table call when that
# package is installed. This tool is purely heuristic: switch the hook off for speed and reproducibility.
try:
    if getattr(fitz, "_get_layout", None):
        fitz._get_layout = None
except Exception:  # pragma: no cover
    pass

# --------------------------------------------------------------------------- #
# Tunables
# --------------------------------------------------------------------------- #
THRESHOLD = 3.5          # score needed for a typographic header
LEARNED_RELAX = 1.5      # score discount for lines in a learned header style
STRICT_WITH_OUTLINE = 1.5  # extra strictness for unlearned styles if anchors exist
CONFIDENT = 5.5          # score regarded as "confident" for style learning
MAX_HEADER_WORDS = 22

# --------------------------------------------------------------------------- #
# Regexes / vocab
# --------------------------------------------------------------------------- #
BOLD_FONT_RE = re.compile(r"(bold|black|heavy|demi|ultra|extrab|semib|[-,]bd\b|cmbx|cmb10|cmssbx)", re.I)
MATH_FONT_RE = re.compile(
    r"(cmmi|cmsy|cmex|cmbsy|cmmib|msam|msbm|eufm|eusm|rsfs|mathit|mathematicalpi|stixmath|cambriamath|lmmath|"
    r"lmmi|lmsy|txmi|txsy|pxmi|pxsy|mtmi|mtsy|mtextra|mathpi|symbol)", re.I)
ITALIC_FONT_RE = re.compile(r"(italic|oblique|slanted|cmti|cmsl|[-,]it\b)", re.I)

DECIMAL_NUM = re.compile(r"^(?P<num>\d{1,3}(?:\.\d{1,3}){0,5})\.?[\s\u00a0]+(?=[A-Z\u00c0-\u00de\"'\u201c(])")
APPENDIX_NUM = re.compile(r"^(?P<num>[A-Z]\.\d{1,2}(?:\.\d{1,2})*)\.?[\s\u00a0]+(?=[A-Z])")
ROMAN_NUM = re.compile(
    r"^(?P<num>(?=[IVXLCDM]+[.)][\s\u00a0])M{0,3}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3}))[.)][\s\u00a0]+\S")
ALPHA_NUM = re.compile(r"^(?P<num>[A-Z])[.)][\s\u00a0]+(?=[A-Z])")
SECTION_WORD = re.compile(
    r"^(?i:chapter|section|part|appendix|article|annex|exhibit|schedule|unit|lesson|module|book|title)"
    r"[\s\u00a0]+(?:\d+(?:\.\d+)*|[IVXLCDM]+|[A-Z]|(?i:one|two|three|four|five|six|seven|eight|nine|ten))\b")
SECTION_SIGN = re.compile(r"^(§|¶)\s?\d")
NUMBER_STRIP = re.compile(
    r"^(?:(?i:chapter|section|part|appendix|article|annex)[\s\u00a0]+)?"
    r"(?:\d{1,3}(?:\.\d{1,3}){0,5}|[A-Z]\.\d{1,2}(?:\.\d+)*|[IVXLCDM]{1,7}|[A-Z])?[.):\s\u00a0\-–—]*")

BARE_NUM = re.compile(
    r"^(?:\d{1,3}(?:\.\d{1,3}){0,5}\.?|[IVXLCDM]{1,7}[.)]?|[A-Z][.)]|[A-Z]\.\d{1,2}(?:\.\d+)*|"
    r"(?i:chapter|section|part|appendix)\s+\S{1,6}|[§¶]\s?\d+(?:\.\d+)*)$")
BARE_PAGE = re.compile(r"^(?:\d{1,4}|[ivxlcdm]{1,7}|[IVXLCDM]{1,7})$")
PAGE_NUM = re.compile(
    r"^[\-–—\s]*(?:(?i:page|p\.|pg\.?)\s*)?(?:\d{1,5}|[ivxlcdm]{1,7})(?:\s*(?:(?i:of)|/)\s*\d{1,5})?[\-–—\s]*$")
CAPTION = re.compile(
    r"^(?i:fig(?:ure)?|tab(?:le)?|listing|algorithm|exhibit|chart|scheme|plate|photo|image|source|note|notes)"
    r"\.?[\s\u00a0]*[A-Z]?\d+(?:[.\-]\d+)*[a-z]?\s*[.:)\-–—|]")
CAPTION_LOOSE = re.compile(
    r"^(?i:fig(?:ure|ura)?|abb(?:ildung)?|tab(?:le|elle|la|leau)?|bild|figur|diagramm|grafik|cuadro|"
    r"graph|chart|listing|algorithm)\.?[\s\u00a0]*\d+(?:[.\-]\d+)*[a-z]?[\s\u00a0]+\S")
BULLET = re.compile(r"^[\u2022\u25aa\u25e6\u2023\u2043\u25cf\u25a0\u25cb\u2219\u00b7*\-–—>▪■●○◆◇►]\s+\S")
ENV_LABEL = re.compile(
    r"^(?i:definition|definitions|theorem|lemma|proposition|corollary|claim|remark|example|conjecture|observation|"
    r"notation|axiom|fact|satz|korollar|folgerung|bemerkung|beispiel|beispiele|d[ée]finition|th[ée]or[èe]me|lemme|"
    r"corollaire|remarque|exemple|d[ée]monstration|definici[óo]n|teorema|lema|corolario|observaci[óo]n|ejemplo|"
    r"proposici[óo]n)"
    r"[\s\u00a0]*\.?[\s\u00a0]*\d+(?:\.\d+)*\b")
PROOF_LABEL = re.compile(r"^(?i:beweis|proof|preuve|prueba|demostraci[óo]n|d[ée]monstration)\b[\s.:]*$")
URL_EMAIL = re.compile(r"(https?://|www\.|\S+@\S+\.\S+|doi:|arxiv:)", re.I)
AFFILIATION = re.compile(
    r"\b(university|universit[äay]t?|institute|department|dept\.|laborator(y|ies)|school of|college|"
    r"corresponding author|e-?mail|inc\.|ltd\.?|gmbh|corp\.|centre|center for)\b", re.I)
TOC_LINE = re.compile(r"^(?P<title>.+?)(?:[\s.·…_\u2024\u2026\-]{2,}|\s)(?P<page>\d{1,4}|[ivxlcdm]{1,7})\s*$")
TOC_TITLES = {"contents", "table of contents", "toc", "table of content", "inhaltsverzeichnis",
              "sommaire", "indice", "índice", "tabla de contenido", "contenido"}

KNOWN_HEADINGS = {
    "abstract", "summary", "executive summary", "introduction", "background", "overview", "preface", "foreword",
    "prologue", "epilogue", "preamble", "related work", "related works", "literature review", "prior work",
    "methods", "method", "methodology", "materials and methods", "experimental", "experimental setup",
    "experiments", "evaluation", "results", "results and discussion", "findings", "discussion", "analysis",
    "conclusion", "conclusions", "concluding remarks", "conclusions and future work", "future work",
    "limitations", "acknowledgments", "acknowledgements", "acknowledgment", "acknowledgement",
    "references", "reference", "bibliography", "works cited", "appendix", "appendices", "supplementary material",
    "supplementary materials", "glossary", "index", "abbreviations", "nomenclature", "list of figures",
    "list of tables", "table of contents", "contents", "keywords", "key words", "index terms", "dedication",
    "about the author", "about the authors", "author contributions", "funding", "data availability",
    "data availability statement", "conflict of interest", "conflicts of interest", "competing interests",
    "ethics statement", "scope", "purpose", "definitions", "objectives", "recommendations", "notes",
    "endnotes", "footnotes", "problem statement", "motivation", "contributions", "preliminaries",
    "problem formulation", "implementation", "discussion and conclusion", "discussion and conclusions",
    "table of figures", "revision history", "document history", "terms and conditions", "disclaimer",
    "copyright", "license", "licence", "table of authorities", "statement of facts", "argument",
    "questions presented", "procedural history", "standard of review", "background and motivation",
}

# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #
@dataclass
class Line:
    page: int                      # 0-indexed
    seq: int                       # reading-order index within page
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    base: float                    # baseline y
    size: float
    bold: bool
    italic: bool
    font: str
    color: int
    block: int
    page_w: float
    page_h: float
    nchars: int
    lead_bold: str = ""            # emphasised run-in lead ("Proof.", "Keywords:")
    pagenum_tail: bool = False     # a right-aligned page number was merged into this line
    kind: str = "line"             # line | table | figure (blocks are never headers)
    # derived
    style: tuple = ()
    family: str = ""
    key: str = ""
    above: Optional["Line"] = None
    below: Optional["Line"] = None
    d_above: float = 0.0
    d_below: float = 0.0
    tight_above: bool = False
    tight_below: bool = False
    running: bool = False
    in_table: bool = False
    toc_page: bool = False
    score: float = -99.0
    reasons: list = field(default_factory=list)

    @property
    def uid(self):
        return (self.page, self.seq)

    @property
    def bbox(self):
        return (round(self.x0, 1), round(self.y0, 1), round(self.x1, 1), round(self.y1, 1))


@dataclass
class Header:
    text: str
    level: int
    page: int                      # 1-indexed
    bbox: Optional[tuple]
    score: float
    source: str                    # outline | toc | typography | learned-style | run-in
    lines: list = field(default_factory=list, repr=False)
    pos: tuple = (0, 0.0)          # (page0, seq) ordering key
    style: tuple = ()
    reasons: list = field(default_factory=list, repr=False)

    def to_dict(self, explain=False):
        d = {"text": self.text, "level": self.level, "page": self.page,
             "bbox": list(self.bbox) if self.bbox else None,
             "score": round(self.score, 2), "source": self.source}
        if explain:
            d["reasons"] = self.reasons
        return d


@dataclass
class Section:
    index: int
    title: str
    level: int
    start_page: int
    end_page: int
    parent: Optional[int]
    path: list
    text: str
    header: Optional[Header] = None

    def to_dict(self, with_text=True):
        d = {"index": self.index, "title": self.title, "level": self.level,
             "start_page": self.start_page, "end_page": self.end_page,
             "parent": self.parent, "path": self.path}
        if with_text:
            d["text"] = self.text
        return d


@dataclass
class Result:
    headers: list
    sections: list
    meta: dict

    def to_dict(self, explain=False, with_text=True):
        return {"meta": self.meta,
                "headers": [h.to_dict(explain) for h in self.headers],
                "sections": [s.to_dict(with_text) for s in self.sections]}


# --------------------------------------------------------------------------- #
# Text helpers
# --------------------------------------------------------------------------- #
def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).replace("\u00ad", "")
    return re.sub(r"\s+", " ", s).strip()


def _key(s: str) -> str:
    s = unicodedata.normalize("NFKD", _norm(s)).lower()
    s = "".join(c for c in s if c.isalnum() or c == " ")
    return re.sub(r"\s+", " ", s).strip()


def _family(font: str) -> str:
    f = re.sub(r"^[A-Z]{6}\+", "", font or "").lower()
    f = re.sub(r"(bold|italic|oblique|regular|roman|medium|semibold|black|light|mt|ps|std|pro|\d+|[^a-z])", "", f)
    return f


def _strip_number(t: str) -> str:
    return NUMBER_STRIP.sub("", t, count=1).strip()


def _numbering(t: str):
    """Return (kind, depth) for the numbering prefix of t, or (None, 0)."""
    m = DECIMAL_NUM.match(t)
    if m:
        return "decimal", m.group("num").count(".") + 1
    if APPENDIX_NUM.match(t):
        return "appendix", APPENDIX_NUM.match(t).group("num").count(".") + 1
    if SECTION_WORD.match(t):
        return "word", 1
    if SECTION_SIGN.match(t):
        return "sign", 1
    if ROMAN_NUM.match(t):
        return "roman", 1
    if ALPHA_NUM.match(t):
        return "alpha", 2
    return None, 0


# --------------------------------------------------------------------------- #
# Extraction
# --------------------------------------------------------------------------- #
def extract_pages(doc, page_range=None):
    pages = []
    flags = fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES
    for pno in range(len(doc)):
        if page_range and pno not in page_range:
            pages.append([])
            continue
        page = doc[pno]
        W, H = page.rect.width, page.rect.height
        d = page.get_text("dict", flags=flags)
        lines = []
        for bi, b in enumerate(d.get("blocks", [])):
            if b.get("type") != 0:
                continue
            for l in b.get("lines", []):
                dx, dy = l.get("dir", (1, 0))
                if dx <= 0 or abs(dy) > 0.15:
                    continue  # rotated / vertical text (margin stamps etc.)
                spans = l.get("spans", [])
                text = _norm("".join(s["text"] for s in spans))
                if not text:
                    continue
                weights = Counter()
                bold_c = ital_c = 0
                total = 0
                color_c = Counter()
                for s in spans:
                    n = len(s["text"].strip())
                    if not n:
                        continue
                    total += n
                    weights[(round(s["size"], 1), s["font"])] += n
                    color_c[s.get("color", 0)] += n
                    if (s["flags"] & 16) or BOLD_FONT_RE.search(s["font"]):
                        bold_c += n
                    if (s["flags"] & 2) or ITALIC_FONT_RE.search(s["font"]):
                        ital_c += n
                if not total:
                    continue
                (size, font), _ = weights.most_common(1)[0]
                # run-in bold lead
                lead = ""
                seen_plain = False
                for s in spans:
                    if not s["text"].strip():
                        if not seen_plain:
                            lead += s["text"]
                        continue
                    is_b = bool(s["flags"] & (16 | 2)) or bool(BOLD_FONT_RE.search(s["font"])) \
                        or bool(ITALIC_FONT_RE.search(s["font"]))
                    if is_b and not seen_plain:
                        lead += s["text"]
                    else:
                        seen_plain = True
                        break
                lead = _norm(lead) if seen_plain else ""
                x0, y0, x1, y1 = l["bbox"]
                lines.append(Line(
                    page=pno, seq=len(lines), text=text, x0=x0, y0=y0, x1=x1, y1=y1,
                    base=spans[0]["origin"][1], size=size, bold=bold_c / total >= 0.6,
                    italic=ital_c / total >= 0.6, font=font, color=color_c.most_common(1)[0][0],
                    block=bi, page_w=W, page_h=H, nchars=total, lead_bold=lead))
        lines = _merge_same_baseline(lines)
        for i, l in enumerate(lines):
            l.seq = i
        pages.append(lines)
    return pages


def _merge_same_baseline(lines):
    """Join separate PDF 'lines' that are one visual line (e.g. '1' <tab> 'Introduction')."""
    i = 0
    while i < len(lines):
        a = lines[i]
        j = 0
        while j < len(lines):
            if j == i:
                j += 1
                continue
            b = lines[j]
            if a.kind != "line" or b.kind != "line":
                j += 1
                continue
            if abs(a.base - b.base) > 0.3 * min(a.size, b.size) or b.x0 < a.x1 - 1.5:
                j += 1
                continue
            gap = b.x0 - a.x1
            sz = max(a.size, b.size)
            ta, tb = a.text.strip(), b.text.strip()
            ok = tail = False
            if gap <= 0.8 * sz:
                ok = True
            elif BARE_NUM.match(ta) and gap <= 8 * sz and not BARE_PAGE.match(tb):
                ok = True
            elif BARE_PAGE.match(tb) and b.x1 > 0.6 * a.page_w and len(ta) > 3 and not BARE_NUM.match(ta) \
                    and gap > 3 * sz:
                ok = tail = True
            if not ok:
                j += 1
                continue
            src = b if (BARE_NUM.match(ta) and a.nchars <= b.nchars) else (a if a.nchars >= b.nchars else b)
            a.text = _norm(a.text + " " + b.text)
            a.x1, a.y0, a.y1 = max(a.x1, b.x1), min(a.y0, b.y0), max(a.y1, b.y1)
            a.size, a.bold, a.italic, a.font, a.color = src.size, src.bold, src.italic, src.font, src.color
            a.nchars += b.nchars
            a.lead_bold = ""
            a.pagenum_tail = a.pagenum_tail or tail
            del lines[j]
            if j < i:
                i -= 1
            j = 0          # a grew to the right: re-scan for a further neighbour
        i += 1
    return lines


# --------------------------------------------------------------------------- #
# Document-level statistics and geometry
# --------------------------------------------------------------------------- #
class Context:
    pass


def _snap_sizes(lines, tol=0.10):
    """Cluster noisy font sizes (OCR / vision-model estimates) into classes (weighted mean-shift, +-tol)."""
    weight = defaultdict(int)
    for l in lines:
        weight[round(l.size, 2)] += l.nchars
    centre = {}
    for v in sorted(weight, key=lambda v: -weight[v]):
        if v in centre:
            continue
        m = v
        for _ in range(8):
            grp = [u for u in weight if u not in centre and abs(u - m) <= tol * m]
            nm = sum(u * weight[u] for u in grp) / sum(weight[u] for u in grp)
            if abs(nm - m) < 1e-6:
                break
            m = nm
        for u in [u for u in weight if u not in centre and abs(u - m) <= tol * m]:
            centre[u] = m
        centre.setdefault(v, v)
    for l in lines:
        l.size = round(centre[round(l.size, 2)], 2)


def _smooth_style_flips(pages, noisy_tol):
    """Undo isolated wrong bold/italic flags: a long line sandwiched tightly between two lines that agree
    with each other but not with it is almost surely a mis-read, not a heading."""
    allines = [l for p in pages for l in p]
    for lines in pages:
        _link_neighbours(lines)
    sizes = Counter()
    for l in allines:
        sizes[l.size] += l.nchars
    body = sizes.most_common(1)[0][0]
    gaps = [l.d_above for l in allines if l.above is not None and abs(l.size - body) <= noisy_tol * body
            and l.d_above < 3.2 * body]
    if len(gaps) < 5:
        return
    pitch = statistics.median(gaps)
    for l in allines:
        a, b = l.above, l.below
        words = len(l.text.split())
        # paragraph-final / paragraph-initial line wearing a stray flag: adopt the neighbour that hugs it
        if a is not None and words >= 6 and l.text.rstrip()[-1] in ".;," and l.d_above <= 1.2 * pitch \
                and abs(a.size - l.size) <= noisy_tol * l.size and (a.bold, a.italic) != (l.bold, l.italic):
            l.bold, l.italic = a.bold, a.italic
            continue
        if b is not None and words >= 9 and l.d_below <= 1.2 * pitch \
                and abs(b.size - l.size) <= noisy_tol * l.size and (b.bold, b.italic) != (l.bold, l.italic):
            l.bold, l.italic = b.bold, b.italic
            continue
        if a is None or b is None or words < 8:
            continue
        if (a.bold, a.italic) == (b.bold, b.italic) and (a.bold, a.italic) != (l.bold, l.italic) \
                and abs(a.size - l.size) <= noisy_tol * l.size and abs(b.size - l.size) <= noisy_tol * l.size \
                and l.d_above <= 1.4 * pitch and l.d_below <= 1.4 * pitch:
            l.bold, l.italic = a.bold, a.italic


def build_context(pages, doc, noisy=False):
    ctx = Context()
    all_lines = [l for p in pages for l in p]
    if noisy:
        tol = 0.10 if noisy is True else float(noisy)
        _snap_sizes(all_lines, tol)
        _smooth_style_flips(pages, tol)
    ctx.all_lines = all_lines
    ctx.n_pages = len(pages)
    for l in all_lines:
        l.style = (round(l.size * 2) / 2, l.bold, l.italic)
        l.family = _family(l.font)
        l.key = _key(l.text)
    style_chars = Counter()
    for l in all_lines:
        style_chars[l.style] += l.nchars
    total = sum(style_chars.values()) or 1
    ctx.style_share = {s: c / total for s, c in style_chars.items()}
    ctx.body_style = style_chars.most_common(1)[0][0] if style_chars else (10.0, False, False)
    ctx.body_size = ctx.body_style[0] or 10.0
    ctx.body_color = Counter(l.color for l in all_lines if l.style == ctx.body_style).most_common(1)
    ctx.body_color = ctx.body_color[0][0] if ctx.body_color else 0
    fam = Counter(l.family for l in all_lines if l.style == ctx.body_style).most_common(1)
    ctx.body_family = fam[0][0] if fam else ""

    # geometry per page: neighbours
    for lines in pages:
        _link_neighbours(lines)
    # body pitch (baseline distance between consecutive body lines)
    gaps = []
    for l in all_lines:
        if l.style == ctx.body_style and l.above is not None and l.above.style == ctx.body_style:
            if l.d_above < 3.2 * ctx.body_size:
                gaps.append(l.d_above)
    ctx.body_pitch = statistics.median(gaps) if len(gaps) >= 5 else 1.2 * ctx.body_size
    ctx.body_pitch = max(ctx.body_pitch, 0.9 * ctx.body_size)
    for l in all_lines:
        thr = max(1.3 * ctx.body_pitch, 1.4 * l.size)
        if l.above is not None:
            l.tight_above = l.d_above <= thr and l.above.style == l.style
        if l.below is not None:
            l.tight_below = l.d_below <= thr and l.below.style == l.style

    # page margins from body lines
    ctx.margins = {}
    glob_l = [l.x0 for l in all_lines if l.style == ctx.body_style]
    glob_r = [l.x1 for l in all_lines if l.style == ctx.body_style]
    gl = statistics.median(glob_l) if glob_l else 0
    gr = sorted(glob_r)[int(0.9 * (len(glob_r) - 1))] if glob_r else 0
    # a stable single text column exists only if body lines share (nearly) one left edge document-wide;
    # slides / two-column pages / scattered layouts have no usable "margin", so margin-note rules must not fire
    gl_sorted = sorted(glob_l)
    ctx.margin_reliable = bool(gl_sorted) and len(gl_sorted) >= 20 and (
        gl_sorted[int(0.75 * (len(gl_sorted) - 1))] - gl_sorted[int(0.25 * (len(gl_sorted) - 1))]
        <= 0.04 * statistics.median(l.page_w for l in all_lines))
    for pno, lines in enumerate(pages):
        xs = [l.x0 for l in lines if l.style == ctx.body_style]
        xe = sorted(l.x1 for l in lines if l.style == ctx.body_style)
        ctx.margins[pno] = (statistics.median(xs) if len(xs) > 3 else gl,
                            xe[int(0.9 * (len(xe) - 1))] if len(xe) > 3 else gr)

    _mark_running(pages, ctx, fuzzy=bool(noisy))
    if doc is not None:
        _mark_tables(doc, pages)
    _mark_toc_pages(pages, ctx)
    return ctx


def _hov(a, b):
    return min(a.x1, b.x1) - max(a.x0, b.x0)


def _link_neighbours(lines):
    for i, a in enumerate(lines):
        best_up = best_dn = None
        du = dd = 1e9
        wa = max(a.x1 - a.x0, 1)
        for j, b in enumerate(lines):
            if i == j:
                continue
            ov = _hov(a, b)
            if ov <= 0.25 * min(wa, max(b.x1 - b.x0, 1)):
                continue
            d = a.base - b.base
            if d > 0.35 * min(a.size, b.size) and d < du:
                du, best_up = d, b
            elif -d > 0.35 * min(a.size, b.size) and -d < dd:
                dd, best_dn = -d, b
        a.above, a.d_above = best_up, (du if best_up else 0.0)
        a.below, a.d_below = best_dn, (dd if best_dn else 0.0)


def _digit_norm(s):
    return re.sub(r"\d+", "#", _key(s))


def _title_like(lines, ctx):
    """Title-sized text (clearly bigger than body, or bold and somewhat bigger). Running headers are small,
    or regular weight, so this separates a continued slide/section title from a page header."""
    med = statistics.median(l.size for l in lines)
    bold = sum(l.bold for l in lines) > len(lines) / 2
    return med >= 1.25 * ctx.body_size or (bold and not ctx.body_style[1] and med >= 1.1 * ctx.body_size)


def _fuzzy_zone_key(zone, text, reps):
    """Map OCR-noisy running-header texts onto one representative key (noisy mode only)."""
    k = _digit_norm(text)
    for rep in reps[zone]:
        if rep == k or SequenceMatcher(None, rep, k).ratio() >= 0.8:
            return rep
    reps[zone].append(k)
    return k


def _mark_running(pages, ctx, fuzzy=False):
    """Mark repeated top/bottom-of-page lines. Section-level running titles only repeat for a few
    consecutive pages, so look for chains of >=3 nearby pages (gap<=2) at a stable y position."""
    zones = defaultdict(list)
    reps = defaultdict(list)
    for lines in pages:
        for l in lines:
            H = l.page_h
            zone = "top" if l.y1 <= 0.13 * H else ("bot" if l.y0 >= 0.87 * H else None)
            if zone:
                k = _fuzzy_zone_key(zone, l.text, reps) if fuzzy else _digit_norm(l.text)
                zones[(zone, k)].append(l)
    n = ctx.n_pages
    min_chain = 2 if n <= 3 else 3
    for (_, k), ls in zones.items():
        if not k:
            continue
        ls = sorted(ls, key=lambda l: l.page)
        chain = [ls[0]]
        chains = []
        for l in ls[1:]:
            if l.page - chain[-1].page <= 2 and abs(l.y0 - chain[-1].y0) <= 0.01 * l.page_h:
                chain.append(l)
            else:
                chains.append(chain)
                chain = [l]
        chains.append(chain)
        for ch in chains:
            npg = len({l.page for l in ch})
            if npg >= min_chain:
                # title-sized text repeated on a few consecutive pages is a continued slide/section title,
                # not a running header (those are small, or repeat on most of the document)
                if _title_like(ch, ctx) and npg < 0.7 * n:
                    continue
                for l in ch:
                    l.running = True
    # a top/bottom-zone line that duplicates a body-zone line on the same or a recent earlier page
    body_keys = defaultdict(list)
    for lines in pages:
        for l in lines:
            if 0.13 * l.page_h < l.y0 and l.y1 < 0.87 * l.page_h and len(l.key) >= 5:
                body_keys[_digit_norm(l.text)].append(l.page)
    for lines in pages:
        for l in lines:
            in_zone = l.y1 <= 0.13 * l.page_h or l.y0 >= 0.87 * l.page_h
            if not in_zone:
                continue
            if PAGE_NUM.match(l.text):
                l.running = True
            elif not _title_like([l], ctx) and any(
                    l.page - 12 <= q <= l.page for q in body_keys.get(_digit_norm(l.text), [])):
                l.running = True
            elif (l.y1 <= 0.045 * l.page_h or l.y0 >= 0.955 * l.page_h) and l.size <= 1.05 * ctx.body_size:
                l.running = True


def _mark_tables(doc, pages):
    for pno, lines in enumerate(pages):
        if len(lines) < 4:
            continue
        try:
            if len(doc[pno].get_cdrawings()) < 4:    # ruled tables need drawn lines/rects
                continue
            tabs = doc[pno].find_tables(strategy="lines").tables
        except Exception:
            continue
        boxes = []
        for t in tabs:
            if len(t.rows) < 2 or t.col_count < 2:
                continue
            try:
                longest = max((len(c or "") for row in t.extract() for c in row), default=0)
            except Exception:
                longest = 0
            if longest > 150:      # a "cell" holding a paragraph = layout false positive, not a data table
                continue
            boxes.append(t.bbox)
        if not boxes:
            continue
        for l in lines:
            cx, cy = (l.x0 + l.x1) / 2, (l.y0 + l.y1) / 2
            if any(b[0] - 1 <= cx <= b[2] + 1 and b[1] - 1 <= cy <= b[3] + 1 for b in boxes):
                l.in_table = True


def _mark_toc_pages(pages, ctx):
    ctx.toc_pages = set()
    limit = max(1, min(len(pages), 30))
    for pno in range(limit):
        lines = [l for l in pages[pno] if not l.running]
        if len(lines) < 5:
            continue
        hits = sum(1 for l in lines if TOC_LINE.match(l.text) and len(l.text) > 6)
        has_title = any(l.key in TOC_TITLES for l in lines)
        if hits >= 0.5 * len(lines) and hits >= 5 or (has_title and hits >= 4):
            ctx.toc_pages.add(pno)
    # continuation pages (a few trailing entries) directly after a TOC page
    for pno in range(1, limit):
        if pno in ctx.toc_pages or (pno - 1) not in ctx.toc_pages:
            continue
        lines = [l for l in pages[pno] if not l.running]
        hits = sum(1 for l in lines if TOC_LINE.match(l.text) and len(l.text) > 6)
        if lines and hits >= 1 and hits >= 0.5 * len(lines):
            ctx.toc_pages.add(pno)
    for pno in ctx.toc_pages:
        for l in pages[pno]:
            l.toc_page = True


# --------------------------------------------------------------------------- #
# Line scoring
# --------------------------------------------------------------------------- #
def score_line(l: Line, ctx) -> float:
    t = l.text
    R = []
    s = 0.0

    def add(name, v):
        nonlocal s
        s += v
        R.append((name, round(v, 2)))

    def reject(name):
        l.reasons = [(name, -99)]
        l.score = -99.0
        return -99.0

    words = len(t.split())
    alpha = sum(c.isalpha() for c in t)
    if l.kind != "line":
        return reject("table/figure block")
    if l.running:
        return reject("running header/footer")
    if MATH_FONT_RE.search(l.font):
        return reject("math font")
    if l.pagenum_tail:
        return reject("trailing right-aligned page number (TOC/index entry)")
    if PAGE_NUM.match(t):
        return reject("page number")
    if alpha < 2 or len(t) < 2:
        return reject("no letters")
    if l.toc_page and l.key not in TOC_TITLES:
        return reject("on TOC page")
    if TOC_LINE.match(t) and re.search(r"(\.{3,}|\u2026|\s{2,})\s*\d+\s*$", t):
        return reject("TOC entry")
    if (CAPTION.match(t) or CAPTION_LOOSE.match(t)) and not SECTION_WORD.match(t):
        return reject("caption")
    if BULLET.match(t):
        return reject("bullet")
    if URL_EMAIL.search(t):
        return reject("url/email")
    if len(t) > 220 or words > 40:
        return reject("too long")
    if l.in_table:
        return reject("inside table")
    if l.lead_bold:
        lw = len(l.lead_bold.split())
        if lw <= 10 and words - lw >= 1:
            return reject("run-in paragraph start")

    # --- typography ------------------------------------------------------
    ratio = l.size / ctx.body_size
    if ratio >= 1.6:
        add("size>=1.6x", 3.5)
    elif ratio >= 1.3:
        add("size>=1.3x", 3.0)
    elif ratio >= 1.15:
        add("size>=1.15x", 2.2)
    elif ratio >= 1.06:
        add("size>=1.06x", 1.2)
    elif ratio >= 1.02:
        add("size>1.02x", 0.3)
    elif ratio <= 0.92:
        add("small text", -2.0)
    body_bold = ctx.body_style[1]
    if l.bold and not body_bold:
        add("bold", 2.2)
    if l.italic and not ctx.body_style[2] and not l.bold:
        add("italic", 1.5)
    letters = [c for c in t if c.isalpha()]
    is_caps = len(letters) >= 3 and all(c.isupper() for c in letters) and words <= 14
    if is_caps:
        add("ALL CAPS", 1.0)
    if l.color != ctx.body_color and l.color not in (0,):
        add("distinct colour", 0.5)
    if l.family and ctx.body_family and l.family != ctx.body_family and ratio >= 0.98:
        add("distinct font", 0.6)

    # --- numbering / vocabulary -----------------------------------------
    kind, depth = _numbering(t)
    stripped = _strip_number(t)
    sk = _key(stripped)
    if kind == "decimal":
        add("decimal numbering", 2.0 if depth == 1 else 2.3)
    elif kind in ("appendix", "word", "sign"):
        add(f"{kind} numbering", 2.4)
    elif kind == "roman":
        add("roman numbering", 1.5)
    elif kind == "alpha":
        add("alpha numbering", 0.8)
    known = sk in KNOWN_HEADINGS or _key(t) in KNOWN_HEADINGS
    if known:
        add("known heading word", 2.0)
    emphasised = ratio >= 1.06 or l.bold or l.italic or is_caps
    if not emphasised and not known and (
            (kind == "decimal" and depth == 1) or kind in ("alpha", "roman")):
        add("plain list-like numbering", -1.2)

    # --- layout ------------------------------------------------------------
    if l.above is not None:
        extra = (l.d_above - ctx.body_pitch) / ctx.body_pitch
        extra -= max(0.0, (l.size / ctx.body_size) - 1) * 0.6   # larger glyphs need more room naturally
        if extra >= 1.0:
            add("space above (large)", 1.5)
        elif extra >= 0.5:
            add("space above", 1.0)
        elif extra >= 0.25:
            add("space above (small)", 0.4)
    else:
        add("top of column", 0.5)
    if l.below is None or l.d_below >= 1.35 * ctx.body_pitch:
        add("space below", 0.4)
    if l.tight_above and l.tight_below:
        add("inside paragraph", -3.5)
    elif l.tight_above or l.tight_below:
        if words > 10 or t.rstrip().endswith("."):
            add("paragraph edge", -2.0)
        else:
            add("multi-line neighbour", -0.5)
    left, right = ctx.margins.get(l.page, (0, l.page_w))
    cx = (l.x0 + l.x1) / 2
    if abs(cx - l.page_w / 2) < 0.02 * l.page_w and l.x0 > left + 0.04 * l.page_w and words <= 14:
        add("centered", 0.4)
    if l.x1 >= right - 0.02 * l.page_w and words > 12 and l.style == ctx.body_style:
        add("fills line", -1.0)

    if (l.bold or l.italic or is_caps) and not l.tight_above and not l.tight_below and words <= 10 \
            and l.style != ctx.body_style:
        add("isolated emphasised line", 0.8)

    # --- content shape -----------------------------------------------------
    if words <= 8:
        add("short", 0.5)
    elif words > 20:
        add("very long", -4.0)
    elif words > 14:
        add("long", -1.5)
    end = t.rstrip()[-1]
    numbered = kind is not None
    if end == ".":
        add("ends with period", -0.5 if (numbered and words <= 8) or sk in KNOWN_HEADINGS else -2.5)
    elif end in ",;":
        add("ends with , ;", -3.0)
    elif end == "?":
        add("question", -0.3)
    first_alpha = next((c for c in t if c.isalpha()), "")
    if first_alpha.islower() and not numbered:
        add("starts lowercase", -3.0)
    digits = sum(c.isdigit() for c in t)
    if digits / max(len(t), 1) > 0.4:
        add("mostly digits", -3.0)
    if t.count(",") >= 2:
        add("many commas", -1.0)
    if l.page == 0 and AFFILIATION.search(t):
        add("affiliation", -3.0)
    if (ENV_LABEL.match(t) and kind != "word") or PROOF_LABEL.match(t):
        add("theorem/proof label", -4.5)
    tokens = re.findall(r"[^\W\d_]+", t)
    if len(tokens) >= 2 and sum(len(x) == 1 for x in tokens) / len(tokens) >= 0.5 and not numbered:
        add("math fragment", -3.0)
    elif sum(len(x) for x in tokens) <= 2 and not numbered and not known:
        add("tiny text", -4.0)
    left, right = ctx.margins.get(l.page, (0, l.page_w))
    if ctx.margin_reliable and right > left and (l.x0 >= right - 0.01 * l.page_w or l.x1 <= left + 0.01 * l.page_w) \
            and l.style != ctx.body_style:
        add("outside text column", -3.0)

    # --- style prior ---------------------------------------------------------
    share = ctx.style_share.get(l.style, 0)
    if l.style != ctx.body_style:
        if share > 0.2:
            add("body-like style", -3.5)
        elif share > 0.1:
            add("frequent style", -1.5)

    l.reasons = R
    l.score = s
    return s


# --------------------------------------------------------------------------- #
# Anchors: outline + printed TOC
# --------------------------------------------------------------------------- #
def _runs(lines, maxn=3):
    """All runs of up to maxn consecutive lines (reading order, close together)."""
    out = []
    for i in range(len(lines)):
        ls = [lines[i]]
        out.append((lines[i].key, ls[:]))
        for k in range(1, maxn):
            if i + k >= len(lines):
                break
            prev, cur = lines[i + k - 1], lines[i + k]
            if prev.below is not cur and not (cur.above is prev):
                break
            ls.append(cur)
            out.append((_key(" ".join(x.text for x in ls)), ls[:]))
    return out


def _match_title(title, runs, used, min_ratio=0.9):
    k = _key(title)
    if not k:
        return None
    ks = _key(_strip_number(_norm(title)))
    best, best_r = None, 0.0
    for rk, ls in runs:
        if any(x.uid in used for x in ls):
            continue
        if rk == k:
            return ls
        r = 0.0
        if ks and (_key(_strip_number(" ".join(x.text for x in ls))) == ks):
            r = 0.97
        elif abs(len(rk) - len(k)) <= max(3, 0.12 * len(k)):
            r = SequenceMatcher(None, rk, k).ratio()
        if r > best_r:
            best, best_r = ls, r
    return best if best_r >= min_ratio else None


def anchors_from_outline(doc, pages, ctx):
    anchors = []
    try:
        toc = doc.get_toc(simple=False)
    except Exception:
        toc = []
    used = set()
    page_runs = {}
    for lvl, title, pg, dest in toc:
        if pg is None or pg < 1 or pg > len(pages):
            continue
        title = _norm(title)
        if not title:
            continue
        found = None
        for cand in (pg - 1, pg - 2, pg):
            if 0 <= cand < len(pages):
                if cand not in page_runs:
                    page_runs[cand] = _runs([l for l in pages[cand] if not l.running])
                found = _match_title(title, page_runs[cand], used)
                if found:
                    break
        if found:
            for x in found:
                used.add(x.uid)
        anchors.append({"level": lvl, "title": title, "page": pg - 1, "lines": found,
                        "y": (dest or {}).get("to", None) if isinstance(dest, dict) else None})
    return anchors


def parse_toc_entries(pages, ctx):
    """Entries from printed TOC pages: dicts with title, printed page, indentation."""
    entries = []
    for pno in sorted(ctx.toc_pages):
        for l in pages[pno]:
            if l.running or l.key in TOC_TITLES:
                continue
            m = TOC_LINE.match(l.text)
            if not m:
                continue
            title = re.sub(r"[\s.·…_\u2024\u2026]+$", "", m.group("title")).strip()
            pg = m.group("page")
            if not title or len(_key(title)) < 2:
                continue
            if pg.isdigit():
                pgn = int(pg)
            else:
                continue  # roman-numbered front-matter entries: skip
            entries.append({"title": title, "printed": pgn, "x0": l.x0, "toc_page": pno})
    return entries


def anchors_from_toc(entries, pages, ctx, exclude_uids):
    if len(entries) < 3:
        return []
    cands = defaultdict(list)    # exact key -> [(page, lines)]
    page_runs = {}
    for pno, lines in enumerate(pages):
        if pno in ctx.toc_pages:
            continue
        page_runs[pno] = _runs([l for l in lines if not l.running and not l.in_table])
        for rk, ls in page_runs[pno]:
            if rk:
                cands[rk].append((pno, ls))
                sk = _key(_strip_number(" ".join(x.text for x in ls)))
                if sk and sk != rk:
                    cands[sk].append((pno, ls))
    # offsets from unique matches
    offs = []
    for e in entries:
        k = _key(e["title"])
        ms = cands.get(k) or cands.get(_key(_strip_number(e["title"]))) or []
        uniq = {(p, ls[0].uid) for p, ls in ms}
        if len(uniq) == 1:
            offs.append(ms[0][0] + 1 - e["printed"])
    offset = Counter(offs).most_common(1)[0][0] if offs else None
    if offset is None:
        return []
    xs = sorted({round(e["x0"]) for e in entries})
    # indentation clusters -> levels
    clusters = []
    for x in xs:
        if not clusters or x - clusters[-1][-1] > 6:
            clusters.append([x])
        else:
            clusters[-1].append(x)
    def lvl_of(x0):
        for i, c in enumerate(clusters):
            if round(x0) in c:
                return i + 1
        return 1
    out, used = [], set(exclude_uids)
    for e in entries:
        target = e["printed"] + offset - 1
        k = _key(e["title"])
        ms = cands.get(k) or cands.get(_key(_strip_number(e["title"]))) or []
        ms = [(p, ls) for p, ls in ms if not any(x.uid in used for x in ls)]
        if not ms:
            continue
        p, ls = min(ms, key=lambda m: abs(m[0] - target))
        if abs(p - target) > 1:
            continue
        for x in ls:
            used.add(x.uid)
        out.append({"level": lvl_of(e["x0"]), "title": e["title"], "page": p, "lines": ls})
    return out


# --------------------------------------------------------------------------- #
# Header construction
# --------------------------------------------------------------------------- #
def _hdr_from_lines(lines, level, source, score, reasons=None):
    text = _norm(" ".join(x.text for x in lines))
    x0 = min(x.x0 for x in lines)
    y0 = min(x.y0 for x in lines)
    x1 = max(x.x1 for x in lines)
    y1 = max(x.y1 for x in lines)
    first = lines[0]
    return Header(text=text, level=level, page=first.page + 1, bbox=(round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)),
                  score=score, source=source, lines=list(lines), pos=(first.page, first.seq), style=first.style,
                  reasons=reasons or first.reasons)


def _hard_ok(l, ctx):
    words = len(l.text.split())
    if words > MAX_HEADER_WORDS or l.running or l.toc_page or (CAPTION.match(l.text) or CAPTION_LOOSE.match(l.text)) and not SECTION_WORD.match(l.text):
        return False
    if l.tight_above and l.tight_below:
        return False
    if l.text.rstrip()[-1] in ",;":
        return False
    return True


def detect_typographic(pages, ctx, learned_styles, strict_extra, run_in, threshold=THRESHOLD):
    """Return {uid: score} accepted lines and extra info."""
    accepted = {}
    for lines in pages:
        for l in lines:
            score_line(l, ctx)
    # style learning from confident lines
    conf = Counter()
    for l in ctx.all_lines:
        if l.score >= CONFIDENT and l.style != ctx.body_style and ctx.style_share.get(l.style, 0) < 0.1:
            conf[l.style] += 1
    learned = set(learned_styles)
    learned |= {s for s, c in conf.items() if c >= 2}
    learned.discard(ctx.body_style)
    ctx.learned = learned
    for l in ctx.all_lines:
        if l.score < -50:
            continue
        thr = threshold + strict_extra
        if l.style in learned and _hard_ok(l, ctx) and l.style != ctx.body_style \
                and all(v > -2.4 for _, v in l.reasons) and not (l.tight_above or l.tight_below):
            thr = threshold - LEARNED_RELAX
            if l.score >= thr:
                accepted[l.uid] = "learned-style" if l.score < threshold + strict_extra else "typography"
                continue
        if l.score >= thr and _hard_ok(l, ctx):
            accepted[l.uid] = "typography"
    # run-in headings (opt-in)
    if run_in:
        for l in ctx.all_lines:
            if l.uid in accepted or not l.lead_bold or l.running or l.toc_page or l.in_table:
                continue
            lead = l.lead_bold.strip()
            lw = len(lead.split())
            rest_words = len(l.text.split()) - lw
            if lw <= 8 and rest_words >= 1 and re.search(r"[.:\u2014\u2013-]$", lead) and l.size >= ctx.body_size * 0.98 \
                    and not ctx.body_style[1] and not _numbering(l.text)[0] == "alpha":
                accepted[l.uid] = "run-in"
    return accepted


def _merge_multiline(lines_sorted, accepted, ctx):
    """Group adjacent accepted lines of the same style into one header."""
    groups, used = [], set()
    for l in lines_sorted:
        if l.uid in used or l.uid not in accepted or accepted[l.uid] == "run-in":
            continue
        grp = [l]
        used.add(l.uid)
        cur = l
        while len(grp) < 3:
            nxt = cur.below
            if nxt is None or nxt.uid in used or nxt.page != cur.page:
                break
            gap_ok = nxt.d_above <= max(1.5 * ctx.body_pitch, 1.6 * cur.size) if nxt.above is cur else False
            same = nxt.style[:2] == cur.style[:2] and abs(nxt.size - cur.size) < 0.05 * cur.size
            starts_new, _ = _numbering(nxt.text)
            new_head = starts_new is not None or nxt.text.split()[0].lower() in ("chapter", "section", "appendix")
            ends_sentence = cur.text.rstrip()[-1] in ".?!:" and not _numbering(cur.text)[0]
            ok_line = nxt.uid in accepted or (nxt.score >= 0.5 and len(nxt.text.split()) <= 12
                                              and nxt.text.rstrip()[-1] not in ".;,")
            if gap_ok and same and not new_head and not ends_sentence and ok_line and not nxt.running:
                # a wrapped header line must be shorter than a full paragraph line and not itself look like body
                grp.append(nxt)
                used.add(nxt.uid)
                cur = nxt
            else:
                break
        groups.append(grp)
    return groups


def _qcolor(c):
    return ((c >> 20) & 15, (c >> 12) & 15, (c >> 4) & 15)


def _deck_levels(headers, ctx, sig):
    """Slide-deck mode. Titles are the styles that open (are topmost on) most pages, and a deck may use several
    title templates of different sizes. All page-opening styles share level 1; every other style is ranked
    by size below them. Triggers only for landscape pages where such styles open most header-bearing pages."""
    own = [h for h in headers if h.lines and h.source not in ("outline", "toc")]
    if len(own) < 6:
        return False
    aspects = sorted(l.page_w / l.page_h for l in ctx.all_lines if l.page_h)
    if not aspects or aspects[len(aspects) // 2] < 1.2:
        return False
    top_on_page = {}
    for h in own:
        l = h.lines[0]
        if l.page not in top_on_page or l.y0 < top_on_page[l.page].lines[0].y0:
            top_on_page[l.page] = h
    n_pages = len(top_on_page)
    if n_pages < 6:
        return False
    key = lambda h: (sig(h), _qcolor(h.lines[0].color))
    opens = Counter(key(h) for h in top_on_page.values())
    opening = {k for k, c in opens.items() if c >= max(2, 0.1 * n_pages)}
    if sum(opens[k] for k in opening) < 0.6 * n_pages:
        return False
    rest = sorted({sig(h) for h in own if key(h) not in opening}, reverse=True)
    rank = {sg: i + 2 for i, sg in enumerate(rest)}
    for h in own:
        h.level = 1 if key(h) in opening else rank[sig(h)]
    return True


def _levels_from_numbering(headers):
    """Noisy-size mode: nesting depth of decimal numbering ('3.1.2' -> 3) is exact; unnumbered headers
    inherit the depth of the numbered header that looks most like them (size, then bold)."""
    num = []
    for h in headers:
        kind, depth = _numbering(h.text)
        if kind == "decimal" and h.lines and h.source not in ("outline", "toc"):
            num.append((h, depth))
    if len(num) < 3:
        return False
    for h, d in num:
        h.level = d
    numbered = {id(h) for h, _ in num}
    # modal depth per (size class, bold)
    by_style = defaultdict(list)
    for h, d in num:
        by_style[(h.lines[0].size, h.lines[0].bold)].append(d)
    max_depth = max(d for _, d in num)
    for h in headers:
        if id(h) in numbered or not h.lines or h.source in ("outline", "toc"):
            continue
        sz, bd = h.lines[0].size, h.lines[0].bold
        keys = [k for k in by_style if k[1] == bd] or list(by_style)
        k = min(keys, key=lambda k: abs(k[0] - sz))
        if sz < min(k0[0] for k0 in by_style) * 0.97 and not bd:
            h.level = max_depth + 1               # smaller than every numbered style: deeper than all of them
        else:
            h.level = Counter(by_style[k]).most_common(1)[0][0]
    return True


def assign_levels(headers, ctx, anchored_levels, noisy=False):
    """Fill header.level using anchors, numbering depth and style ranking."""
    def sig(h):
        l = h.lines[0] if h.lines else None
        caps = bool(l) and sum(c.isalpha() for c in h.text) >= 3 and h.text.upper() == h.text
        st = h.style or (10, False, False)
        return (st[0], st[1], caps, st[2])

    style_level = {}
    # learn from anchors
    by_sig = defaultdict(list)
    for h in headers:
        if h.source in ("outline", "toc") and h.lines:
            by_sig[sig(h)].append(h.level)
    for sg, lv in by_sig.items():
        style_level[sg] = Counter(lv).most_common(1)[0][0]
    all_sigs = sorted({sig(h) for h in headers if h.style}, reverse=True)
    for sg in all_sigs:
        if sg in style_level:
            continue
        if not style_level:
            continue
    if not style_level:
        for i, sg in enumerate(all_sigs):
            style_level[sg] = i + 1
    else:
        anchored = sorted(style_level.items(), key=lambda kv: kv[0], reverse=True)
        for sg in all_sigs:
            if sg in style_level:
                continue
            above = [lv for a, lv in anchored if a > sg]
            style_level[sg] = (max(above) if above else 0) + 1
            if above:
                # keep strictly deeper than nearest bigger anchored style, but not deeper than next smaller
                below = [lv for a, lv in anchored if a < sg]
                if below and style_level[sg] >= min(below):
                    style_level[sg] = max(above)
            else:
                style_level[sg] = 1
    for h in headers:
        if h.source in ("outline", "toc"):
            continue
        h.level = style_level.get(sig(h), 1)
    deck = _deck_levels(headers, ctx, sig)
    ctx.deck_mode = deck
    # numbering depth refinement inside a signature group
    groups = defaultdict(list)
    for h in headers:
        if h.source in ("outline", "toc"):
            continue
        kind, depth = _numbering(h.text)
        if kind == "decimal":
            groups[sig(h)].append((h, depth))
    for sg, hs in groups.items():
        depths = {d for _, d in hs}
        if len(depths) > 1:
            mn = min(depths)
            for h, d in hs:
                h.level = style_level[sg] + (d - mn)
    if noisy:
        _levels_from_numbering(headers)
    # normalise to contiguous 1..k
    lv = sorted({h.level for h in headers})
    remap = {v: i + 1 for i, v in enumerate(lv)}
    for h in headers:
        h.level = remap[h.level]


# --------------------------------------------------------------------------- #
# Title detection (page 1)
# --------------------------------------------------------------------------- #
def _front_matter_filter(headers, pages, ctx, learned):
    """On paper-like first pages drop author/affiliation lines between title and abstract."""
    first_kw = None
    for h in headers:
        if h.page == 1 and _key(_strip_number(h.text)) in ("abstract", "introduction", "summary"):
            first_kw = h
            break
    if not first_kw or not first_kw.lines:
        return headers
    ky = first_kw.lines[0].y0
    sizes = [h.lines[0].size for h in headers if h.page == 1 and h.lines and h.lines[0].y0 < ky]
    if not sizes:
        return headers
    top = max(sizes)
    out = []
    for h in headers:
        if h.page == 1 and h.lines and h.lines[0].y0 < ky and h.source in ("typography", "learned-style"):
            if h.lines[0].size < top * 0.97 and h.style not in learned:
                continue
        out.append(h)
    return out


# --------------------------------------------------------------------------- #
# Section building
# --------------------------------------------------------------------------- #
def build_sections(headers, pages, ctx):
    sections = []
    # linear order of all body lines
    flat = [(l.page, l.seq, l) for p in pages for l in p]
    hdr_lines = {}
    for hi, h in enumerate(headers):
        for l in h.lines:
            hdr_lines[l.uid] = hi

    def pos_index(h):
        if h.lines:
            return (h.lines[0].page, h.lines[0].seq)
        return h.pos

    heads = sorted(range(len(headers)), key=lambda i: (pos_index(headers[i]), i))
    headers[:] = [headers[i] for i in heads]
    hdr_lines = {}
    for hi, h in enumerate(headers):
        for l in h.lines:
            hdr_lines[l.uid] = hi
    starts = [pos_index(h) for h in headers]

    buckets = defaultdict(list)
    pre = []
    hp = 0
    for pg, sq, l in flat:
        if l.running or PAGE_NUM.match(l.text) and (l.y1 <= 0.13 * l.page_h or l.y0 >= 0.87 * l.page_h):
            continue
        if l.uid in hdr_lines:
            continue
        while hp + 1 < len(headers) and starts[hp + 1] <= (pg, sq):
            hp += 1
        if not headers or starts[0] > (pg, sq):
            pre.append(l)
        else:
            buckets[hp].append(l)

    def join(ls):
        paras, cur, prev = [], [], None
        for l in ls:
            if l.kind != "line":                       # table / figure: its own block, newlines preserved
                if cur:
                    paras.append(" ".join(cur))
                    cur = []
                paras.append(l.text)
                prev = None
                continue
            if prev is not None and prev.text.endswith("-") and l.text[:1].islower() and cur:
                cur[-1] = cur[-1][:-1] + l.text
            else:
                cur.append(l.text)
            prev = l
        if cur:
            paras.append(" ".join(cur))
        return paras[0] if len(paras) == 1 else "\n\n".join(paras)

    if pre:
        sections.append(Section(0, "", 0, pre[0].page + 1, pre[-1].page + 1, None, [], join(pre)))
    stack = []   # (level, section index)
    for hi, h in enumerate(headers):
        while stack and stack[-1][0] >= h.level:
            stack.pop()
        parent = stack[-1][1] if stack else None
        path = (sections[parent].path + [h.text]) if parent is not None else [h.text]
        body = buckets.get(hi, [])
        end_page = body[-1].page + 1 if body else h.page
        sec = Section(len(sections), h.text, h.level, h.page, max(end_page, h.page), parent, path, join(body), h)
        sections.append(sec)
        stack.append((h.level, sec.index))
    return sections


# --------------------------------------------------------------------------- #
# Main API
# --------------------------------------------------------------------------- #
def sectionize_pdf(path, *, use_outline=True, use_toc=True, run_in=False, threshold=None,
                   page_range=None, password=None, max_level=None, drop_title=False) -> Result:
    """Sectionize a PDF that has a text layer.

    max_level: keep only headers with level <= max_level (1 = top level only). Levels are assigned first, so
               they are relative to everything that was found; sections of kept headers absorb their children.
    drop_title: also drop the detected document title (level 0)."""
    doc = fitz.open(path)
    if doc.needs_pass and not doc.authenticate(password or ""):
        raise ValueError("PDF is encrypted; supply password=")
    pages = extract_pages(doc, page_range)
    if not any(pages):
        return Result([], [], {"pages": len(doc), "warnings": [
            "No text layer found (scanned PDF?). Run OCR / a vision model first and use sectionize_records()."]})
    return _analyze(pages, doc, len(doc), str(path), use_outline, use_toc, run_in,
                    THRESHOLD if threshold is None else threshold, noisy=False,
                    max_level=max_level, drop_title=drop_title)


def _analyze(pages, doc, n_pages, source, use_outline, use_toc, run_in, threshold, noisy,
             max_level=None, drop_title=False) -> Result:
    warnings = []
    ctx = build_context(pages, doc, noisy)
    anchors, learned_styles, methods = [], set(), []
    anchor_uids = set()

    if use_outline and doc is not None:
        o = anchors_from_outline(doc, pages, ctx)
        if o:
            methods.append("outline")
            anchors += [dict(a, source="outline") for a in o]
            for a in o:
                for x in (a["lines"] or []):
                    anchor_uids.add(x.uid)
    if use_toc and ctx.toc_pages:
        entries = parse_toc_entries(pages, ctx)
        t = anchors_from_toc(entries, pages, ctx, anchor_uids)
        if t:
            methods.append("toc")
            anchors += [dict(a, source="toc") for a in t]
            for a in t:
                for x in a["lines"]:
                    anchor_uids.add(x.uid)

    # score every line (needed for style learning from anchors too)
    for l in ctx.all_lines:
        score_line(l, ctx)
    for a in anchors:
        if a["lines"] and a["lines"][0].style != ctx.body_style:
            learned_styles.add(a["lines"][0].style)
    # a style learned from anchors must be reasonably rare to be trusted
    learned_styles = {s for s in learned_styles if ctx.style_share.get(s, 0) < 0.1}

    strict_extra = STRICT_WITH_OUTLINE if (use_outline and "outline" in methods and len(anchors) >= 5) else 0.0
    accepted = detect_typographic(pages, ctx, learned_styles, strict_extra, run_in, threshold)
    methods.append("typography")

    # anchors first
    headers = []
    for a in anchors:
        lines = a["lines"]
        if lines:
            h = _hdr_from_lines(lines, a["level"], a["source"], 10.0, [("anchor:" + a["source"], 10.0)])
        else:
            h = Header(text=a["title"], level=a["level"], page=a["page"] + 1, bbox=None, score=8.0,
                       source=a["source"] + "-unmatched", lines=[], pos=(a["page"], -1))
            if a["page"] < len(pages) and a.get("y") is not None:
                try:
                    ty = float(a["y"][1]) if not hasattr(a["y"], "y") else float(a["y"].y)
                    pl = pages[a["page"]]
                    idx = next((l.seq for l in pl if l.y0 >= ty - 2), len(pl))
                    h.pos = (a["page"], idx - 0.5)
                except Exception:
                    pass
        headers.append(h)

    # typographic headers (skip anything already anchored)
    cand_lines = [l for l in ctx.all_lines if l.uid in accepted and l.uid not in anchor_uids]
    cand_lines.sort(key=lambda l: (l.page, l.seq))
    for grp in _merge_multiline(cand_lines, {l.uid: accepted[l.uid] for l in cand_lines}, ctx):
        src = accepted[grp[0].uid]
        sc = min(x.score for x in grp)
        h = _hdr_from_lines(grp, 1, src, sc)
        headers.append(h)
    for l in cand_lines:
        if accepted[l.uid] == "run-in":
            h = _hdr_from_lines([l], 1, "run-in", l.score)
            h.text = l.lead_bold.rstrip(" .:—–-")
            headers.append(h)

    headers = _front_matter_filter(headers, pages, ctx, ctx.learned)

    # remove duplicates (same lines) and sort
    seen, uniq = set(), []
    for h in sorted(headers, key=lambda h: (h.pos, -h.score)):
        k = (h.page, _key(h.text), h.lines[0].uid if h.lines else None)
        if k in seen:
            continue
        seen.add(k)
        uniq.append(h)
    headers = uniq

    # title: biggest line on page 1, ≥1.4x body size, unique size
    p1 = [h for h in headers if h.page == 1 and h.lines and h.source in ("typography", "learned-style")]
    if p1:
        big = max(p1, key=lambda h: h.lines[0].size)
        if big.lines[0].size >= 1.4 * ctx.body_size and _numbering(big.text)[0] is None and sum(
                1 for h in headers if h.lines and abs(h.lines[0].size - big.lines[0].size) < 0.04 * big.lines[0].size) == 1:
            big.reasons = list(big.reasons) + [("document title", 0)]
            big.source = big.source + "+title"

    assign_levels(headers, ctx, None, noisy=bool(noisy))
    for h in headers:
        if h.source.endswith("+title"):
            h.level = 0
    # re-normalise so top level is 1 (title stays 0)
    nz = sorted({h.level for h in headers if h.level > 0})
    remap = {v: i + 1 for i, v in enumerate(nz)}
    for h in headers:
        if h.level > 0:
            h.level = remap[h.level]

    if drop_title:
        headers = [h for h in headers if h.level > 0]
    if max_level is not None:
        headers = [h for h in headers if h.level <= max_level]
    sections = build_sections(headers, pages, ctx)
    meta = {"deck_mode": bool(getattr(ctx, "deck_mode", False)), "max_level": max_level, "file": source, "pages": n_pages, "body_font_size": ctx.body_size,
            "methods": methods, "n_outline_or_toc_anchors": len(anchors),
            "learned_styles": sorted([list(s) for s in ctx.learned]), "warnings": warnings}
    return Result(headers, sections, meta)


# --------------------------------------------------------------------------- #
# Records input (OCR / vision-model extraction instead of a PDF text layer)
# --------------------------------------------------------------------------- #
RECORD_SCHEMA = """
One JSON object per text LINE, in reading order (column by column), grouped by page:
  page        int    1-based page number                                   (default 1)
  text        str    the line's text, exactly as printed                   (REQUIRED)
  bbox        [x0,y0,x1,y1]  pixels in the rendered page image, origin top-left   (strongly recommended)
  size_rel    float  text height relative to normal body text (body = 1.0, a heading ~1.3)   (recommended)
  size        float  absolute font/text height in any unit (used instead of size_rel if given)
  bold, italic  bool                                                       (recommended)
  in_table, math  bool  line is inside a table / is (part of) a formula      (optional, avoids false positives)
Block records (never headers; kept in the section text):
  {"kind": "table",  "rows": [[...], ...], "bbox": [...]}          -> rendered as a markdown table
  {"kind": "figure", "label": "...", "text": "...", "bbox": [...]} -> rendered as [FIGURE: label] ... [/FIGURE]
Only when there is NO bbox (a weaker fallback; geometry is synthesised from these):
  gap_before  float  blank lines between this line and the previous one (0 = directly under it)
  align       'left' | 'center' | 'right'
  indent      int    0,1,2.. indentation steps
  zone        'top' | 'bottom' | null   line sits in the page header / footer margin (running titles, page numbers)
Page size comes from page_size=(w,h) / {"page_size": [w,h]} or per-record page_w / page_h; it is guessed from the
bboxes if missing.
"""


def _synth_page(recs, W):
    """No bboxes: build a plausible layout from relative cues. Returns (geometry list, flow height)."""
    geo, y = [], 0.0
    prev_size = 20.0
    for i, r in enumerate(recs):
        text = _norm(str(r["text"]))
        rel = float(r["size_rel"]) if r.get("size_rel") else None
        size = float(r["size"]) if r.get("size") else 20.0 * (rel or 1.0)
        h = size * 1.2 * (4 if r.get("_block") else 1)       # a block takes a few lines of room
        zone = (r.get("zone") or "").lower()
        width = min(len(text) * 0.5 * size, 0.8 * W)
        al = (r.get("align") or "left").lower()
        x0 = (W - width) / 2 if al == "center" else (W - 0.1 * W - width if al == "right"
                                                      else 0.1 * W + 40.0 * int(r.get("indent", 0) or 0))
        if zone in ("top", "bottom"):
            geo.append(dict(zone=zone, x0=x0, x1=x0 + width, h=h, size=size))
            continue
        gap = float(r.get("gap_before", 0) or 0)
        y += gap * 1.25 * max(prev_size, size) if i else 0.0
        geo.append(dict(zone=None, x0=x0, x1=x0 + width, y0=y, h=h, size=size))
        y += h + 0.05 * size
        prev_size = size
    return geo, y


def _to_bool(v):
    if isinstance(v, str):
        return v.strip().lower() in ("true", "1", "yes", "y")
    return bool(v)


def _to_float(v, default=None):
    try:
        f = float(v)
        return f if f == f and abs(f) != float("inf") else default
    except (TypeError, ValueError):
        return default


def _clean_record(r):
    """Coerce a model-produced record to sane types; unusable fields are dropped instead of raising."""
    r = dict(r)
    for k in ("bold", "italic", "math", "in_table"):
        if k in r:
            r[k] = _to_bool(r[k])
    for k in ("size_rel", "size", "gap_before", "page_w", "page_h"):
        if k in r:
            v = _to_float(r[k])
            if v is None or (k in ("size_rel", "size", "page_w", "page_h") and v <= 0):
                r.pop(k)
            else:
                r[k] = v
    bb = r.get("bbox")
    if bb is not None:
        vals = [_to_float(v) for v in bb] if isinstance(bb, (list, tuple)) and len(bb) == 4 else None
        if not vals or any(v is None for v in vals):
            r.pop("bbox")
        else:
            r["bbox"] = vals
    for k in ("page", "indent"):
        if k in r:
            v = _to_float(r[k])
            r[k] = int(v) if v is not None else (1 if k == "page" else 0)
    return r


def _md_table(rows):
    rows = [[str(c if c is not None else "").replace("|", "\\|").replace("\n", " ").strip() for c in row]
            for row in rows if isinstance(row, (list, tuple))]
    if not rows:
        return ""
    n = max(len(r) for r in rows)
    rows = [r + [""] * (n - len(r)) for r in rows]
    out = ["| " + " | ".join(rows[0]) + " |", "|" + " --- |" * n]
    out += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(out)


def _block_text(r):
    """Text of a table / figure record (None when the record is an ordinary line)."""
    kind = str(r.get("kind", "line")).lower()
    if kind == "table":
        return _md_table(r.get("rows") or []) or str(r.get("text", "")).strip()
    if kind == "figure":
        label = _norm(str(r.get("label", "")))
        body = _norm(str(r.get("text", "")))
        return f"[FIGURE: {label}]\n{body}\n[/FIGURE]" if (label or body) else ""
    return None


def lines_from_records(records, page_size=None):
    """records -> list[list[Line]] (one list per page), same structure extract_pages() returns."""
    by_page = defaultdict(list)
    for r in records:
        if not isinstance(r, dict):
            continue
        r = _clean_record(r)
        bt = _block_text(r)
        if bt is not None:
            if bt:
                r = dict(r, _block=bt)
                r["text"] = "block"
                by_page[int(r.get("page", 1)) - 1].append(r)
        elif _norm(str(r.get("text", ""))):
            by_page[int(r.get("page", 1)) - 1].append(r)
    if not by_page:
        return []
    npages = max(by_page) + 1

    def has_boxes(recs):
        return any(r.get("bbox") and len(r["bbox"]) == 4 for r in recs)

    # page geometry
    dims = {}
    for pno in range(npages):
        recs = by_page.get(pno, [])
        W = next((r["page_w"] for r in recs if r.get("page_w")), None) or (page_size[0] if page_size else None)
        Hh = next((r["page_h"] for r in recs if r.get("page_h")), None) or (page_size[1] if page_size else None)
        boxes = [r["bbox"] for r in recs if r.get("bbox") and len(r["bbox"]) == 4]
        if (not W or not Hh) and boxes:       # assume symmetric margins
            W = W or max(b[2] for b in boxes) + min(b[0] for b in boxes)
            Hh = Hh or max(b[3] for b in boxes) + min(b[1] for b in boxes)
        dims[pno] = [W or 1000.0, Hh]
    # synthetic pages share one page height so that repeated top/bottom lines line up across pages
    synth = {pno: _synth_page(by_page.get(pno, []), dims[pno][0]) for pno in range(npages)
             if not has_boxes(by_page.get(pno, []))}
    synth_H = max([page_size[1] if page_size else 0] + [t / 0.8 for _, t in synth.values()] + [1400.0])

    pages = []
    for pno in range(npages):
        recs = by_page.get(pno, [])
        W, Hh = dims[pno]
        lines = []
        if pno in synth:
            Hh = synth_H
            geo, _ = synth[pno]
            top_y = 0.03 * Hh
            bot_y = 0.97 * Hh - sum(g["h"] for g in geo if g["zone"] == "bottom")
        for i, r in enumerate(recs):
            block = r.get("_block")
            text = block if block is not None else _norm(str(r["text"]))
            rel = float(r["size_rel"]) if r.get("size_rel") else None
            if pno in synth:
                g = geo[i]
                if g["zone"] == "top":
                    y0 = top_y
                    top_y += g["h"]
                elif g["zone"] == "bottom":
                    y0 = bot_y
                    bot_y += g["h"]
                else:
                    y0 = 0.10 * Hh + g["y0"]
                x0, x1, y1, size = g["x0"], g["x1"], y0 + g["h"], g["size"]
                base = y0 + 0.78 * g["h"]
            else:
                x0, y0, x1, y1 = (float(v) for v in r["bbox"])
                if y1 < y0:
                    y0, y1 = y1, y0
                if x1 < x0:
                    x0, x1 = x1, x0
                h = max(y1 - y0, 1.0)
                size = float(r["size"]) if r.get("size") else (20.0 * rel if rel else h / 1.15)
                base = y0 + 0.78 * h
            lines.append(Line(
                page=pno, seq=i, text=text, x0=x0, y0=y0, x1=x1, y1=y1, base=base, size=round(size, 2),
                bold=bool(r.get("bold")), italic=bool(r.get("italic")), font=str(r.get("font", "")),
                color=int(r.get("color", 0) or 0), block=i, page_w=float(W), page_h=float(Hh or 1400.0),
                nchars=1 if block is not None else max(len(text.replace(" ", "")), 1)))
            if block is not None:
                lines[-1].kind = str(r.get("kind")).lower()
                lines[-1].base = lines[-1].y1          # distance to the next line is measured from the block's bottom
                lines[-1].size = 20.0 if not (r.get("size") or rel) else lines[-1].size
            if r.get("math"):
                lines[-1].font = "symbol-math"     # matches MATH_FONT_RE -> rejected as a heading
            lines[-1].in_table = bool(r.get("in_table"))
        if pno not in synth:
            lines = _merge_same_baseline(lines)
        for i, l in enumerate(lines):
            l.seq = i
        pages.append(lines)
    return pages


def sectionize_records(records, *, page_size=None, run_in=False, threshold=None, use_toc=True,
                       size_tolerance=0.10, max_level=None, drop_title=False) -> Result:
    """Sectionize from per-line records produced by OCR or a vision model (see RECORD_SCHEMA).

    size_tolerance: estimated sizes within +-this fraction are treated as one size class (0 disables the
    clustering and the bold/italic mis-read smoothing; use 0 only for exact sizes)."""
    if isinstance(records, dict):
        page_size = records.get("page_size", page_size)
        records = records.get("records", [])
    pages = lines_from_records(records, page_size)
    if not any(pages):
        return Result([], [], {"pages": 0, "warnings": ["no usable records"]})
    return _analyze(pages, None, len(pages), "<records>", False, use_toc, run_in,
                    THRESHOLD if threshold is None else threshold, noisy=size_tolerance,
                    max_level=max_level, drop_title=drop_title)


# --------------------------------------------------------------------------- #
# Vision-model glue: render pages -> prompt -> parse -> sectionize_records
# --------------------------------------------------------------------------- #
_PROMPT_TEMPLATE = r"""You are a document-and-diagram extraction engine. Convert ONE page image into JSON Lines (one JSON object per line) for a downstream document-sectioning program. Never chat, explain, or add commentary. Your entire response is the JSON Lines and nothing else: no preamble, no closing remarks, no code fences, no enclosing array, no commas between objects. If the page has nothing to extract, output nothing.

Emit the objects in reading order: top-to-bottom, left-to-right. If there are multiple columns, finish one column completely before starting the next.

Every object must be valid JSON on a single physical line. Escape quotation marks inside strings as \" and never put a raw line break inside a string.

THREE KINDS OF OBJECT

1) Text line (the default; "kind" may be omitted):
{LINE_EXAMPLE}

2) Table:
{TABLE_EXAMPLE}

3) Figure, graph, diagram, or image:
{FIGURE_EXAMPLE}

TEXT LINES
- Emit one object per PRINTED line, exactly as it breaks on the page. Do not merge wrapped lines into paragraphs. Do not split one printed line into several. Do not skip short lines: headings, list items, captions, footnotes, labels, running headers, footers and page numbers are all ordinary lines and must be included.
- "text": transcribe exactly: same words, spelling, punctuation, casing. If a word is split by a hyphen at the end of the line, keep the hyphen. If a word is unreadable, write [ILLEGIBLE]. Never guess.
{LINE_RULES}- "size_rel": the height of this line's letters relative to the normal body text of the page (the most common text size on the page = 1.0). Choose the closest of 0.8, 1.0, 1.2, 1.4, 1.7, 2.0, 2.5.
- "bold" and "italic": include the key ONLY when it is true; omit it otherwise. Judge each line by its own letterforms, not by its neighbours.
- "math": include as true ONLY when the line is part of a displayed formula, and transcribe the formula as LaTeX.
- Do not label, rank, or interpret lines: no "heading", "title", "level", or "paragraph" fields. Report only what is printed and how it looks.
- Text that sits inside a table or inside a figure does NOT become separate lines: it belongs in the table's "rows" or the figure's description. A caption printed above or below a table or figure is an ordinary text line.

TABLES
"rows" is a list of rows and each row is a list of cell strings. Keep every row and column exactly as shown, including empty cells (""). For a merged cell, put its text in the first covered cell and "" in the others. The header row, if any, comes first.

FIGURES
Put ALL description inside the figure object's "text" string, as one continuous line of 3-6 sentences. "label" is a one-line title for the figure.
For graphs: name axes, units, each series label, and approximate data points or trend. For diagrams: name every labeled part and how parts connect. For photos and illustrations: describe only the content and what it is meant to show.
Never mention colors, backgrounds, paper texture, fonts, pushpins, or any other decorative or visual styling inside a figure description. If a detail carries no information, omit it. (This restriction applies to figure descriptions only; "bold" and "italic" on text lines are required.)

Identify curves, bars, wedges, or regions by their labels (D, D', S, "Revenue," "70", etc.), never by color. If unlabeled, call it "the first/second [curve/bar/wedge/line]" by position.

Core principle for all charts: Ink first, math second. Describe only marks that are visibly drawn in the image. Any data list, formula, or total printed in the text is a cross-check, never a source for generating marks you cannot see. If your reading of the image and the text's data disagree, report what the image shows and flag the discrepancy; do not "correct" the image toward the data.

General chart rules: read axis titles and tick values first; state the numeric range of each axis exactly as printed, and if the highest plotted value exceeds the top tick, say so. Prefer printed data labels over visual estimation; if estimating, say approximate. Report labels exactly as printed; do not round, reorder, or relabel.

Pie charts: list every wedge as an explicit pair: category (from in-wedge label and/or legend) and the numeric label printed inside or next to that wedge. Read the wedge label and number together so you do not attach a number to the wrong wedge. Use the legend to translate each marker shape (pattern, hatch, dot fill, solid, etc.) into its category name, then match that category to its wedge. After listing all wedges, verify printed percentages sum to about 100% (or printed counts sum to the stated total). If not, recheck each wedge before finalizing. If the text gives the raw data list, recompute each category's share and confirm each wedge's printed percentage matches; report the wedge share that matches the data. Name wedges by category label or printed percentage, never by color and never only by first/second/third.

Bar charts and histograms, in this exact order:
Step 1 - Count. Before reading any heights, count the visible bars in the image and note their left-to-right positions and how many bars there are total. A "visible bar" is a filled, outlined, hatched, or otherwise drawn rectangle with nonzero height. Do not count an axis line, an axis tick, a gridline, or empty space as a bar.
Step 2 - Read. For each visible bar, pair its x-axis position (category or bin) with its y-axis height. On a histogram, match each visible bar to the bin interval it actually spans; do not shift a bar's height onto a neighboring bin.
Step 3 - Cross-check. Only after Steps 1 and 2 are complete, compare against any data list or total printed in the text. If the data list implies a bar at an x-position where no bar is visible, do NOT add a bar; state "no bar visible in the X-Y bin" and, if relevant, note that the data implies items in that bin. If the visible bars sum to less than a stated total, that means items fall in bins with no visible bar; do not invent bars to reach the total.
Never report a height of 0 as a bar. A bin with no drawn bar is "no bar," not "a bar of height 0" and never "a bar of height 1."
If a bar's height is ambiguous, use axis ticks and any data labels; state approximate if estimated. Check the y-axis top tick: if any bar exceeds it, note that the printed axis does not cover the plotted data.

Line charts and scatter plots: name each axis, unit, and range. Identify each series by its legend label (never by color); for each series list several representative (x, y) points, note trend (rising, falling, flat, peaked), and note crossings or intersections naming both series. If a series is broken or a point is missing, say so.

Dot plots: for each x-axis position, read the y-value of the dot(s) at that x. Distinguish a single data point from a cluster: a short vertical run of dots is usually one plotted value rendered with a dotted/dashed style, not several data points. Cross-check with the underlying data list: the number of plotted points should equal the number of data items, and each point's y-value should match a listed value. If a dot's y-value is ambiguous, report approximate and cite the axis ticks used.

Flowcharts and diagrams: name the top node, then walk top-to-bottom and left-to-right. For each edge, state which node it leaves and which node it enters. State every node label exactly as printed; if a node is unlabeled, call it "the unlabeled [position] box." Do not skip branches: if a node splits into three children, list all three and which arrow goes where. Do not merge two sibling nodes into one description. If the diagram encodes a hierarchy or classification, reproduce the hierarchy inline in the "text" string as a nested numbered list such as "1) A (a) B (b) C 2) D", since line breaks are not allowed inside a string.

Photos and illustrations: describe only the content and what it is meant to show.

The only objects you may produce are text lines, tables, and figures exactly as defined above. Do not invent any other kinds, fields, tags, or labels. Output only the JSON Lines, in the order the content appears on the page."""


def _build_vision_prompt(with_bbox=True):
    if with_bbox:
        subs = {
            "LINE_EXAMPLE": '{"text":"...","bbox":[x0,y0,x1,y1],"size_rel":1.0,"bold":true,"italic":true}',
            "TABLE_EXAMPLE": '{"kind":"table","bbox":[x0,y0,x1,y1],"rows":[["cell","cell"],["cell",""]]}',
            "FIGURE_EXAMPLE": '{"kind":"figure","bbox":[x0,y0,x1,y1],"label":"one-line label","text":"3-6 sentences..."}',
            "LINE_RULES": '- "bbox": tight box around that line (or table, or figure) in image pixels, with the origin at the '
                          'top-left corner of the image: [x_left, y_top, x_right, y_bottom].\n',
        }
    else:
        subs = {
            "LINE_EXAMPLE": '{"text":"...","size_rel":1.0,"gap_before":0,"align":"left","indent":0,"zone":null,"bold":true}',
            "TABLE_EXAMPLE": '{"kind":"table","gap_before":1,"rows":[["cell","cell"],["cell",""]]}',
            "FIGURE_EXAMPLE": '{"kind":"figure","gap_before":1,"label":"one-line label","text":"3-6 sentences..."}',
            "LINE_RULES": '- "gap_before": the number of blank lines between this object and the previous one (0 = directly '
                          'below it, 1 = one blank line, 2 = a large gap). The same key is allowed on tables and figures.\n'
                          '- "align": "left", "center" or "right". "indent": 0, 1 or 2 indentation steps.\n'
                          '- "zone": "top" if the line is a running header in the top margin, "bottom" if it is a footer or '
                          'page number in the bottom margin, otherwise null.\n',
        }
    out = _PROMPT_TEMPLATE
    for k, v in subs.items():
        out = out.replace("{" + k + "}", v)
    return out


VISION_PROMPT = _build_vision_prompt(True)
VISION_PROMPT_NO_BBOX = _build_vision_prompt(False)


def render_pages(path, dpi=150, page_range=None, password=None):
    """Yield (page_number_1based, png_bytes, (width_px, height_px)) for each page."""
    doc = fitz.open(path)
    if doc.needs_pass and not doc.authenticate(password or ""):
        raise ValueError("PDF is encrypted; supply password=")
    for pno in range(len(doc)):
        if page_range and pno not in page_range:
            continue
        pix = doc[pno].get_pixmap(dpi=dpi, alpha=False)
        yield pno + 1, pix.tobytes("png"), (pix.width, pix.height)


def parse_model_json(text):
    """Tolerant parser for model output. Accepts JSON Lines, a JSON array, {"lines": [...]}, code fences,
    chatter around the JSON, and truncated output (every complete object is kept)."""
    if isinstance(text, list):
        return [d for d in text if isinstance(d, dict)]
    if not isinstance(text, str):
        return []
    t = re.sub(r"```(?:jsonl|ndjson|json)?", "", text).strip()
    starts = [k for k in (t.find("["), t.find("{")) if k != -1]
    if not starts:
        return []
    i = min(starts)
    # 1. one JSON document: array, wrapper object, or a single record
    for closer in ("]", "}"):
        j = t.rfind(closer)
        if j > i:
            try:
                data = json.loads(t[i:j + 1])
            except ValueError:
                continue
            if isinstance(data, list):
                return [d for d in data if isinstance(d, dict)]
            if isinstance(data, dict):
                for key in ("lines", "records", "items"):
                    if isinstance(data.get(key), list):
                        return [d for d in data[key] if isinstance(d, dict)]
                return [data]
    # 2. JSON Lines
    out = []
    for ln in t.splitlines():
        ln = ln.strip().rstrip(",")
        if ln.startswith("{"):
            try:
                d = json.loads(ln)
            except ValueError:
                continue
            if isinstance(d, dict):
                out.append(d)
    if out:
        return out
    # 3. salvage complete flat objects from damaged / truncated output
    for m in re.finditer(r"\{[^{}]*\}", t):
        try:
            d = json.loads(m.group(0))
        except ValueError:
            continue
        if isinstance(d, dict):
            out.append(d)
    return out


def sectionize_with_vlm(path, vlm, *, dpi=150, with_bbox=True, bbox_scale=None, page_range=None,
                        size_tolerance=0.10, run_in=False, threshold=None, password=None, prompt=None,
                        max_level=None, drop_title=False) -> Result:
    """Sectionize a (possibly scanned) PDF by letting a vision-language model transcribe each page.

    vlm(png_bytes, prompt, page_number) -> str     your model call; return the raw text it produced
    bbox_scale: None = coordinates are pixels of the image you sent. 1000 = model emits 0-1000 normalised
                coordinates. (W, H) = pixels of the *resized* image the model actually saw (e.g. when the
                runtime downsizes your render because of a max-pixels limit).
    """
    prompt = prompt or (VISION_PROMPT if with_bbox else VISION_PROMPT_NO_BBOX)
    records, size = [], None
    for pno, png, (w, h) in render_pages(path, dpi, page_range, password):
        size = (w, h)
        for r in parse_model_json(vlm(png, prompt, pno)):
            r = dict(r)
            r["page"], r["page_w"], r["page_h"] = pno, w, h
            bb = r.get("bbox")
            if bb and len(bb) == 4 and bbox_scale:
                sw, sh = (bbox_scale if isinstance(bbox_scale, (tuple, list)) else (bbox_scale, bbox_scale))
                try:
                    r["bbox"] = [float(bb[0]) * w / sw, float(bb[1]) * h / sh,
                                 float(bb[2]) * w / sw, float(bb[3]) * h / sh]
                except (TypeError, ValueError):
                    r.pop("bbox", None)
            if not with_bbox:
                r.pop("bbox", None)
            records.append(r)
    res = sectionize_records(records, page_size=size, run_in=run_in, threshold=threshold,
                             size_tolerance=size_tolerance, max_level=max_level, drop_title=drop_title)
    res.meta["source"] = "vlm"
    res.meta["file"] = str(path)
    return res


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def evaluate(pred, truth, min_ratio=0.93, max_level=None):
    """pred: Result.headers; truth: list of {"text","page"(1-idx),"level"?}. Match on text+page."""
    if max_level is not None:      # compare only the top levels: drop deeper headers and deeper truth entries
        pred = [h for h in pred if h.level <= max_level]
        truth = [t for t in truth if t.get("level") is None or t["level"] <= max_level]
    P = [(_key(h.text), h.page, h.level) for h in pred]
    T = [(_key(t["text"]), int(t["page"]), t.get("level")) for t in truth]
    tp = 0
    used = set()
    lvl_ok = 0
    missed = []
    for tk, tp_, tl in T:
        hit = None
        for i, (pk, pp, pl) in enumerate(P):
            if i in used or pp != tp_:
                continue
            if pk == tk or (pk and tk and (pk in tk or tk in pk) and min(len(pk), len(tk)) >= 0.8 * max(len(pk), len(tk))) \
                    or SequenceMatcher(None, pk, tk).ratio() >= min_ratio:
                hit = i
                break
        if hit is None:
            missed.append(tk)
        else:
            used.add(hit)
            tp += 1
            if tl is not None and P[hit][2] == tl:
                lvl_ok += 1
    fp = [P[i][0] for i in range(len(P)) if i not in used]
    prec = tp / len(P) if P else 0.0
    rec = tp / len(T) if T else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    out = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
           "tp": tp, "fp": len(fp), "fn": len(missed), "false_positives": fp, "missed": missed}
    if any(t[2] is not None for t in T):
        out["level_accuracy"] = round(lvl_ok / max(tp, 1), 4)
    return out


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _tree(result: Result, explain=False):
    lines = []
    for h in result.headers:
        ind = "  " * max(h.level - 1, 0)
        tag = "TITLE" if h.level == 0 else f"H{h.level}"
        lines.append(f"{ind}[{tag}] p{h.page:<3} {h.text}   ({h.source}, {h.score:.1f})")
        if explain and h.reasons:
            lines.append(f"{ind}        " + ", ".join(f"{n}{v:+g}" for n, v in h.reasons))
    return "\n".join(lines)


def _md(result: Result):
    out = []
    shift = 1 if any(s.level == 0 and s.title for s in result.sections) else 0
    for s in result.sections:
        if s.level == 0 and not s.title:
            if s.text:
                out.append(s.text + "\n")
            continue
        out.append("#" * min(max(s.level + shift, 1), 6) + " " + s.title + "\n")
        if s.text:
            out.append(s.text + "\n")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Detect headers and sectionize a PDF.")
    ap.add_argument("pdf", nargs="?", help="PDF with a text layer")
    ap.add_argument("--records", metavar="LINES.json",
                    help="OCR / vision-model line records instead of a PDF (python -c 'import pdf_sectionizer as p;"
                         "print(p.RECORD_SCHEMA)' shows the format)")
    ap.add_argument("--page-size", nargs=2, type=float, metavar=("W", "H"), help="page image size for --records")
    ap.add_argument("-f", "--format", choices=["tree", "json", "md"], default="tree")
    ap.add_argument("-o", "--output")
    ap.add_argument("--explain", action="store_true", help="show scoring reasons per header")
    ap.add_argument("--no-outline", action="store_true", help="ignore embedded bookmarks")
    ap.add_argument("--no-toc", action="store_true", help="ignore the printed table of contents")
    ap.add_argument("--run-in", action="store_true", help="also detect bold run-in headings ('Proof.')")
    ap.add_argument("--threshold", type=float, help=f"score threshold (default {THRESHOLD})")
    ap.add_argument("--max-level", type=int, metavar="N",
                    help="keep only headers up to level N (1 = highest level only); also filters --eval truth")
    ap.add_argument("--top", action="store_true", help="shortcut for --max-level 1")
    ap.add_argument("--no-title", action="store_true", help="drop the detected document title (level 0)")
    ap.add_argument("--no-text", action="store_true", help="omit section text in JSON")
    ap.add_argument("--eval", metavar="TRUTH.json", help="score against ground truth [{text,page,level?}]")
    ap.add_argument("--password")
    a = ap.parse_args(argv)

    max_level = 1 if a.top else a.max_level
    if a.records:
        res = sectionize_records(json.load(open(a.records, encoding="utf-8")), page_size=tuple(a.page_size) if a.page_size else None,
                                 run_in=a.run_in, threshold=a.threshold, use_toc=not a.no_toc,
                                 max_level=max_level, drop_title=a.no_title)
    elif a.pdf:
        res = sectionize_pdf(a.pdf, use_outline=not a.no_outline, use_toc=not a.no_toc, run_in=a.run_in,
                             threshold=a.threshold, password=a.password,
                             max_level=max_level, drop_title=a.no_title)
    else:
        ap.error("give a PDF or --records LINES.json")
    for w in res.meta.get("warnings", []):
        print("WARNING:", w, file=sys.stderr)

    if a.eval:
        truth = json.load(open(a.eval))
        rep = evaluate(res.headers, truth, max_level=max_level)
        txt = json.dumps(rep, indent=2, ensure_ascii=False)
    elif a.format == "json":
        txt = json.dumps(res.to_dict(explain=a.explain, with_text=not a.no_text), indent=2, ensure_ascii=False)
    elif a.format == "md":
        txt = _md(res)
    else:
        txt = _tree(res, a.explain)
    if a.output:
        with open(a.output, "w", encoding="utf-8") as f:
            f.write(txt)
    else:
        print(txt)


if __name__ == "__main__":
    main()