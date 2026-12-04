#!/usr/bin/env python3
"""
pptx_sectionizer.py - robust section-header detection for PowerPoint files
(.pptx natively; legacy .ppt/.pps/.odp are converted through LibreOffice).

Same architecture and scoring philosophy as pdf_sectionizer.py, but it reads
the real PowerPoint object model (shapes, placeholders, inherited styles,
tables, groups, sections, notes) instead of guessing from glyph positions.

Detection pipeline
------------------
 1. Extract paragraphs -> TextLine objects. Shapes are visited recursively
    (groups with their coordinate transforms), placeholders inherit position,
    size, bold, colour and bullets from layout/master, tables are flagged,
    rotated / vertical text is dropped, reading order = title first, then
    top-to-bottom / left-to-right.
 2. Remove noise: footer / date / slide-number placeholders, running
    headers/footers repeated across slides, page numbers.
 3. Merge wrapped titles (a title split over several paragraphs) and
    detached numbers ("2.1" in one box / "Background" in another).
 4. Score every line with weighted signals grouped into small, named helpers:
        _score_font_size      size, max-size-on-slide
        _score_placeholder    title placeholder (strong, PPTX-specific)
        _score_text_style     caps, title-case
        _score_numbering      numbering, list-run, standard heading
        _score_length         text length
        _score_punctuation    sentence-end / colon / lowercase start
        _score_rejects        bullet, indented, caption, TOC, URL, mono, table
        _score_geometry       fills line, centred
        _score_position       first-on-slide, near-top, space before/after
        _score_color          matches the deck's header colour
        _score_slide_title    per-slide title safety net
 5. Accept lines above threshold, then RECOVER missed headers by style
    propagation and a "one title per slide" safety net.
 6. Assign levels: PowerPoint section (outline) > numbering depth (1.2.3) >
    layout hint (Title Slide / Section Header) > learned style->level map >
    font-size rank.
 7. Build a nested Section tree (content before the first header is kept).
    Speaker notes are attached to the section that owns the slide.

Header selection criteria (identical to the PDF version)
--------------------------------------------------------
 * Highest font size on the slide (signal ``max_size_on_slide``).
 * Top of the slide (``first_on_slide`` / ``near_top_of_slide``).
 * Bold / italic / normal are all acceptable - none is rewarded or penalised.
 * Document-wide consistent colour: learned from the max-size line of each
   slide and rewarded (``header_color_match``) - but only when it differs from
   the body-text colour, otherwise it would reward every line.
 * No 2- or 3-character lines (``HEADER_MIN_CHARS``) - hard reject.
 * Headers must contain letters - a pure-numeric line is hard-rejected.

PPTX-only extras
----------------
 * Title placeholders are a strong signal (and may start lowercase: "iPhone").
 * PowerPoint *sections* (the named groups in the slide sorter) become
   level-1 headers, slide titles go one level below them.
 * Without sections, slides using a "Title Slide" / "Section Header" layout
   hint level 1.
 * When a slide has a title placeholder, other lines on it need a much higher
   score to also become headers (``SECOND_HEADER_EXTRA``).
 * Real bullets / paragraph indent levels are known exactly, so they are
   penalised directly instead of guessed from a "-" glyph.

Usage:  python pptx_sectionizer.py lecture2.pptx [--debug] [--json out.json]
Needs:  pip install python-pptx   (LibreOffice only for legacy .ppt input)
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field, asdict, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE, PP_PLACEHOLDER
from pptx.oxml.ns import qn

# ============================================================================
# Constants
# ============================================================================

EMU_PER_PT = 12700.0
P14_NS = "http://schemas.microsoft.com/office/powerpoint/2010/main"

HEADER_MIN_CHARS = 4           # never accept a header shorter than this
HEADER_MAX_CHARS = 100
HEADER_MAX_WORDS = 12
MIN_FONT_RATIO_FOR_HEADER = 1.04
TOP_OF_SLIDE_RATIO = 0.25      # y_top within this fraction of slide height = "near top"
LIST_RUN_PENALTY = 2.5         # confirmed list item ("1. ...", "2. ...") in a run
BORDERLINE_BAND = 1.2          # score band just under the threshold = "borderline"
SECOND_HEADER_EXTRA = 2.0      # extra score needed for a 2nd header on a titled slide

DEFAULT_FONT_PT = 18.0
CHAR_WIDTH_EM = 0.5            # average glyph width used to estimate text extents
LINE_HEIGHT_EM = 1.2
LEVEL_INDENT_PT = 18.0

LAYOUT_SECTION_RE = re.compile(r"^(title slide|section header|section|divider|chapter|part)\b", re.I)

# ============================================================================
# 1. Data structures
# ============================================================================


@dataclass
class TextLine:
    """One paragraph of slide text, with estimated geometry (in points)."""
    text: str
    font_size: float
    is_bold: bool
    slide_number: int
    y_top: float
    y_bottom: float = 0.0
    x0: float = 0.0
    x1: float = 0.0
    slide_width: float = 720.0
    slide_height: float = 540.0
    font_name: str = ""
    is_mono: bool = False
    is_italic: bool = False
    color: str = ""              # "rgb:RRGGBB" or "scheme:accent1"
    in_table: bool = False
    is_noise: bool = False
    gap_above: Optional[float] = None
    gap_below: Optional[float] = None
    idx: int = -1
    span: Tuple[int, int] = (-1, -1)
    # --- PPTX-specific ---------------------------------------------------
    ph: str = ""                 # title | subtitle | body | footer | date | slide_number | other | ""
    is_bullet: bool = False
    indent: int = 0              # paragraph level (0 = top level)
    shape_id: int = -1
    row_key: Optional[Tuple[int, int]] = None   # (table shape id, row) for table cells
    layout_hint: Optional[int] = None           # 1 for Title Slide / Section Header layouts
    virtual: bool = False        # synthetic line for a PowerPoint section name


@dataclass
class HeaderCandidate:
    line: TextLine
    features: Dict[str, float]
    score: float = 0.0
    hard_reject: bool = False
    number_depth: int = 0
    bookmark_level: Optional[int] = None    # PowerPoint section -> 1
    level_hint: Optional[int] = None        # layout hint
    source: str = "score"                   # score | propagated | slide-title | pptx-section


@dataclass
class Section:
    title: str
    level: int
    content: str
    slide_start: int
    slide_end: int = 0
    notes: str = ""
    subsections: List["Section"] = field(default_factory=list)


@dataclass
class DocInfo:
    n_slides: int = 0
    is_deck: bool = True
    sections: List[str] = field(default_factory=list)       # PowerPoint section names
    notes: Dict[int, str] = field(default_factory=dict)     # slide number -> speaker notes
    hidden: List[int] = field(default_factory=list)


# ============================================================================
# 2. Text helpers / regexes  (shared with the PDF version)
# ============================================================================

_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u200e\u200f\u00ad\ufeff"), None)


def clean_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).translate(_ZERO_WIDTH)
    return re.sub(r"\s+", " ", s).strip()


def norm_key(s: str) -> str:
    """Aggressive normalisation for comparisons (letters+digits only)."""
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", s).lower())


BOLD_FONT_RE = re.compile(
    r"(bold|black|heavy|semibold|demibold|demi|extrabold|ultrabold"
    r"|(?<![a-z])(bd|blk|medi)(?![a-z]))", re.I)
MONO_FONT_RE = re.compile(
    r"(mono|courier|consolas|typewriter|menlo|inconsolata|cmtt|lucidaconsole|sourcecode)", re.I)

KEYWORD_RE = re.compile(
    r"^(?:(chapter|part|unit|module|lecture|week|day|appendix)"
    r"|(section|lesson|topic|exercise|problem|question)"
    r"|(الفصل|الباب|الوحدة|المحاضرة|الجزء|الملحق)"
    r"|(القسم|الدرس|السؤال|التمرين))"
    r"\s*(?:\d+|[IVXLC]+|[A-Z]|[\u0660-\u0669]+)?\b[.:)\-–—]?", re.I)
MULTI_NUM_RE = re.compile(r"^((?:\d{1,2}|[A-Z])(?:\.\d{1,2}){1,5})\.?\s+")
SINGLE_NUM_RE = re.compile(r"^(\d{1,3})([.)]?)\s+")
ROMAN_RE = re.compile(r"^([IVXLC]{1,6})([.)])\s+")
LETTER_RE = re.compile(r"^([A-Z])([.)])\s+")
NUM_ONLY_RE = re.compile(r"^(?:\d{1,2}(?:\.\d{1,2})*|[IVXLC]+|[A-Z])[.)]?$")

BULLET_RE = re.compile(
    "^[\u2022\u2023\u25e6\u2043\u2219\u25aa\u25ab\u25cf\u25cb\u25a0\u25a1\u2013\u2014"
    "\\-*\u00b7\u2713\u2714\u27a2\u27a4\u25ba\u25b6\u2192\uf000-\uf8ff]\\s*")
CAPTION_RE = re.compile(
    r"^(fig(ure)?|table|tab|listing|algorithm|eq(uation)?|chart|شكل|جدول)\.?\s*\d", re.I)
TOC_LEADER_RE = re.compile(r"(\.{3,}|(\.\s){3,}|…+)\s*\d+\s*$")
URL_RE = re.compile(r"https?://|www\.|\S+@\S+\.\S+")
PAGE_NUM_RE = re.compile(
    r"^(?:(?:page|slide)\s*)?\d{1,4}(?:\s*(?:of|/)\s*\d{1,4})?$|^[-–—]\s*\d+\s*[-–—]$"
    r"|^[ivxlc]{1,6}$", re.I)
CONT_RE = re.compile(r"\(?\s*(cont(inued)?\.?|تابع)\s*\)?\s*$", re.I)
SENTENCE_END = (".", ";", ",", "!")
CONNECTORS = {"of", "and", "for", "the", "in", "on", "to", "with", "a", "an", "&",
              "or", "by", "at", "from", "as", "vs", "via",
              "و", "في", "من", "على", "إلى"}

STANDARD_HEADINGS = {
    "abstract", "introduction", "background", "related work", "literature review",
    "methodology", "methods", "materials and methods", "method", "approach",
    "experiments", "results", "results and discussion", "discussion", "evaluation",
    "conclusion", "conclusions", "future work", "references", "bibliography",
    "acknowledgments", "acknowledgements", "appendix", "appendices", "summary",
    "overview", "contents", "table of contents", "preface", "foreword", "glossary",
    "index", "outline", "agenda", "objectives", "learning objectives", "questions",
    "exercises", "review", "recap", "takeaways", "key points", "problem statement",
    "motivation", "goals", "next steps", "thank you", "q&a",
    "الملخص", "المقدمة", "الخاتمة", "المراجع", "نظرة عامة", "الأهداف", "الفهرس", "ملخص",
}


def non_lower(rest: str) -> bool:
    rest = rest.lstrip()
    return bool(rest) and (not rest[0].isalpha() or not rest[0].islower())


def parse_numbering(text: str) -> Optional[Tuple[str, int, str]]:
    """-> (kind, depth, remaining_title) or None."""
    t = text.strip()
    m = KEYWORD_RE.match(t)
    if m:
        depth = 2 if (m.group(2) or m.group(4)) else 1
        return "keyword", depth, t[m.end():].strip(" :.-–—")
    m = MULTI_NUM_RE.match(t)
    if m and non_lower(t[m.end():]):
        return "multi", m.group(1).count(".") + 1, t[m.end():]
    m = SINGLE_NUM_RE.match(t)
    if m and non_lower(t[m.end():]):
        return ("single" if m.group(2) == "." or not m.group(2) else "paren"), 1, t[m.end():]
    m = ROMAN_RE.match(t)
    if m and non_lower(t[m.end():]):
        return "roman", 1, t[m.end():]
    m = LETTER_RE.match(t)
    if m and non_lower(t[m.end():]):
        return "letter", 1, t[m.end():]
    return None


# ============================================================================
# 3. Heuristic header detector
# ============================================================================


class HeuristicHeaderDetector:
    """Heuristic, fully self-tuning header detector."""

    def __init__(self, body_font_size: Optional[float] = None, threshold: float = 3.0,
                 propagate_styles: bool = True, slide_safety_net: bool = True):
        self.body_font_size = body_font_size
        self.threshold = threshold
        self.propagate_styles = propagate_styles
        self.slide_safety_net = slide_safety_net
        self.borderline: List[HeaderCandidate] = []
        self.body: float = body_font_size or DEFAULT_FONT_PT

    # -------------------------------------------------------------- public API
    def detect(self, lines: List[TextLine], doc: Optional[DocInfo] = None
               ) -> List[Tuple[HeaderCandidate, int]]:
        doc = doc or DocInfo()
        self.doc = doc
        virtual = [l for l in lines if l.virtual]
        active = [l for l in lines if not l.is_noise and not l.virtual]
        if not active and not virtual:
            return []
        self.slide_title: Dict[int, int] = {}
        if active:
            self._prepare(active)
            merged = self._merge_wrapped(active)
            self.slide_title = self._pick_slide_titles(merged) if doc.is_deck else {}
        else:
            merged = []

        cands = [self._make_candidate(ln) for ln in merged]
        accepted = [c for c in cands if c.score >= self.threshold and not c.hard_reject]
        accepted = self._one_title_filter(accepted)

        if self.propagate_styles and accepted:
            accepted += self._one_title_filter(self._propagate(cands, accepted), accepted)
        if doc.is_deck and self.slide_safety_net and merged:
            accepted += self._slide_safety_net(cands, accepted)

        accepted_ids = {id(c) for c in accepted}
        self.borderline = [
            c for c in cands
            if id(c) not in accepted_ids and not c.hard_reject
            and c.score >= self.threshold - BORDERLINE_BAND
        ]

        # PowerPoint sections are authoritative level-1 headers.
        for v in virtual:
            accepted.append(HeaderCandidate(
                v, {"pptx_section": 99.0}, 99.0, False, 0, 1, None, "pptx-section"))

        accepted.sort(key=lambda c: c.line.span[0])
        levels = self._assign_levels(accepted)
        return [(c, levels[i]) for i, c in enumerate(accepted)]

    # -------------------------------------------------------------- preparation
    def _prepare(self, lines: List[TextLine]) -> None:
        self._compute_body_size(lines)
        self._compute_layout_anchors(lines)
        self._compute_vertical_gaps(lines)
        self._compute_neighbours(lines)
        self._compute_slide_stats(lines)

    def _compute_body_size(self, lines: List[TextLine]) -> None:
        if self.body_font_size:
            self.body = self.body_font_size
            return
        w: Counter = Counter()
        for l in lines:
            w[round(l.font_size * 2) / 2] += len(l.text)
        self.body = w.most_common(1)[0][0] if w else DEFAULT_FONT_PT

    def _compute_layout_anchors(self, lines: List[TextLine]) -> None:
        body_lines = [l for l in lines if abs(l.font_size - self.body) <= 0.6 and len(l.text) > 25]
        base = body_lines or lines
        self.left = Counter(round(l.x0) for l in base).most_common(1)[0][0]
        rights = sorted(l.x1 for l in base)
        self.right = rights[int(0.95 * (len(rights) - 1))]
        self.text_width = max(self.right - self.left, 1.0)

    def _compute_vertical_gaps(self, lines: List[TextLine]) -> None:
        by_slide: Dict[int, List[TextLine]] = defaultdict(list)
        for l in lines:
            by_slide[l.slide_number].append(l)
        gaps: List[float] = []
        for sl in by_slide.values():
            prev: Optional[TextLine] = None
            for l in sl:
                l.gap_above = l.gap_below = None
                if prev is not None and l.y_top >= prev.y_top - 1:
                    g = l.y_top - prev.y_bottom
                    l.gap_above, prev.gap_below = g, g
                    if abs(l.font_size - self.body) <= 0.6 and abs(prev.font_size - self.body) <= 0.6:
                        gaps.append(g)
                prev = l
        pos = [g for g in gaps if -1 < g < 2 * self.body]
        self.median_gap = max(statistics.median(pos) if pos else 0.25 * self.body, 0.15 * self.body)

    def _compute_neighbours(self, lines: List[TextLine]) -> None:
        self.prev_line, self.next_line = {}, {}
        for i, l in enumerate(lines):
            self.prev_line[l.idx] = lines[i - 1] if i and lines[i - 1].slide_number == l.slide_number else None
            self.next_line[l.idx] = (lines[i + 1] if i + 1 < len(lines)
                                     and lines[i + 1].slide_number == l.slide_number else None)

    def _compute_slide_stats(self, lines: List[TextLine]) -> None:
        """Per slide: max font size and the colour of that max-size line.

        The dominant header colour across the deck is derived from these
        per-slide colours; it is rewarded only if it differs from the body
        text colour.
        """
        self.slide_max_size: Dict[int, float] = {}
        for l in lines:
            cur = self.slide_max_size.get(l.slide_number)
            if cur is None or l.font_size > cur:
                self.slide_max_size[l.slide_number] = l.font_size
        slide_header_color: Dict[int, str] = {}
        for l in lines:
            if not l.color:
                continue
            mx = self.slide_max_size.get(l.slide_number, 0.0)
            if mx > 0 and l.font_size >= mx - 0.05:
                slide_header_color[l.slide_number] = l.color
        self.doc_header_color = (Counter(slide_header_color.values()).most_common(1)[0][0]
                                 if slide_header_color else "")
        body_colors: Counter = Counter()
        for l in lines:
            if l.color and abs(l.font_size - self.body) <= 0.6:
                body_colors[l.color] += len(l.text)
        self.body_color = body_colors.most_common(1)[0][0] if body_colors else ""

    # -------------------------------------------------------------- merging
    @staticmethod
    def _same_style(a: TextLine, b: TextLine) -> bool:
        """Lines merge only if they share a font size - bold, italic and colour
        are all acceptable header styles and don't affect the decision."""
        return abs(a.font_size - b.font_size) <= 0.4

    def _can_merge(self, cur: TextLine, nxt: TextLine) -> bool:
        if cur.slide_number != nxt.slide_number or nxt.is_noise:
            return False
        gap = nxt.y_top - cur.y_bottom
        if gap > 0.9 * cur.font_size or gap < -0.5 * cur.font_size:
            return False
        # Detached number ("2.1" in one box, "Background" in another).
        if NUM_ONLY_RE.match(cur.text) and len(cur.text) <= 8:
            return nxt.x0 >= cur.x0 - 2 and abs(nxt.y_top - cur.y_top) < cur.font_size * 2
        # Everything else merges only inside ONE shape: separate text boxes are
        # separate ideas in a slide (unlike wrapped lines in a PDF).
        if cur.shape_id != nxt.shape_id or cur.in_table or nxt.in_table:
            return False
        if not self._same_style(cur, nxt):
            return False
        if cur.is_bullet or nxt.is_bullet or cur.text.endswith(SENTENCE_END):
            return False
        if parse_numbering(nxt.text) or nxt.text.lower() in STANDARD_HEADINGS:
            return False
        r = cur.font_size / self.body
        near_top = cur.y_top <= TOP_OF_SLIDE_RATIO * cur.slide_height
        if not (r >= MIN_FONT_RATIO_FOR_HEADER or near_top or cur.gap_above is None):
            return False
        if self._score(cur)[0] < self.threshold - 1.0:
            return False
        if self.doc.is_deck:
            return True
        long_first = (cur.x1 - cur.x0) >= 0.55 * self.text_width
        last_word = cur.text.split()[-1].lower().strip(",:;")
        return (long_first or nxt.text[:1].islower() or last_word in CONNECTORS
                or cur.text.endswith((",", "-", "–", ":")))

    def _merge_wrapped(self, lines: List[TextLine]) -> List[TextLine]:
        out: List[TextLine] = []
        i = 0
        while i < len(lines):
            cur = replace(lines[i], span=(lines[i].idx, lines[i].idx))
            while i + 1 < len(lines) and self._can_merge(cur, lines[i + 1]):
                nxt = lines[i + 1]
                cur = replace(
                    cur,
                    text=clean_text(cur.text + " " + nxt.text),
                    font_size=max(cur.font_size, nxt.font_size),
                    is_bold=cur.is_bold and nxt.is_bold,
                    is_italic=cur.is_italic and nxt.is_italic,
                    color=cur.color or nxt.color,
                    y_bottom=nxt.y_bottom,
                    x0=min(cur.x0, nxt.x0), x1=max(cur.x1, nxt.x1),
                    gap_below=nxt.gap_below,
                    span=(cur.span[0], nxt.idx))
                i += 1
            out.append(cur)
            i += 1
        return out

    # -------------------------------------------------------------- scoring
    def _make_candidate(self, ln: TextLine) -> HeaderCandidate:
        score, features, hard, depth = self._score(ln)
        c = HeaderCandidate(ln, features, score, hard, depth)
        if not self.doc.sections:               # layout hints only without real sections
            c.level_hint = ln.layout_hint
        return c

    def _score(self, ln: TextLine) -> Tuple[float, Dict[str, float], bool, int]:
        """-> (score, features, hard_reject, number_depth).

        Hard-reject means "definitely not a header" - no signal can rescue it."""
        f: Dict[str, float] = {}
        t = ln.text
        num = parse_numbering(t)
        depth = num[1] if num else 0
        rest = num[2] if num else t
        letters = [c for c in t if c.isalpha()]

        if len(t) < HEADER_MIN_CHARS:
            return -10.0, {"too_short": -10.0}, True, 0
        if not letters and not NUM_ONLY_RE.match(t):
            return -10.0, {"no_letters": -10.0}, True, 0

        hard = False
        f.update(self._score_font_size(ln))
        f.update(self._score_placeholder(ln))
        f.update(self._score_text_style(t, rest, letters))
        f.update(self._score_numbering(ln, t, num, rest))
        f.update(self._score_length(t))
        hard = self._score_punctuation(ln, t, num, letters, f) or hard
        hard = self._score_rejects(ln, t, f) or hard
        f.update(self._score_geometry(ln))
        f.update(self._score_position(ln))
        f.update(self._score_color(ln))
        f.update(self._score_slide_title(ln))
        return sum(f.values()), f, hard, depth

    # ------- individual signal groups --------------------------------------
    def _score_font_size(self, ln: TextLine) -> Dict[str, float]:
        f: Dict[str, float] = {}
        r = ln.font_size / self.body if self.body else 1.0
        f["size"] = (3.5 if r >= 1.5 else 3.0 if r >= 1.25 else 2.0 if r >= 1.1
                     else 0.8 if r >= 1.04 else -1.5 if r < 0.9 else 0.0)
        mx = self.slide_max_size.get(ln.slide_number, 0.0)
        if mx > 0 and ln.font_size >= mx - 0.05:
            f["max_size_on_slide"] = 3.5
        return f

    @staticmethod
    def _score_placeholder(ln: TextLine) -> Dict[str, float]:
        """PPTX-only: the author explicitly marked this as the slide's title."""
        return {"title_placeholder": 4.0} if ln.ph == "title" else {}

    @staticmethod
    def _score_text_style(t: str, rest: str, letters: List[str]) -> Dict[str, float]:
        """Caps / title-case. Bold and italic are intentionally NOT scored."""
        if len(letters) >= 3 and t.upper() == t and any(c.isupper() for c in t):
            return {"caps": 1.0}
        words = [w for w in re.findall(r"[^\W\d_]+", rest) if len(w) > 3]
        if len(words) >= 2 and sum(w[0].isupper() for w in words) / len(words) >= 0.7:
            return {"titlecase": 0.5}
        return {}

    def _score_numbering(self, ln: TextLine, t: str,
                         num: Optional[Tuple[str, int, str]], rest: str) -> Dict[str, float]:
        f: Dict[str, float] = {}
        if num:
            kind = num[0]
            f["numbering"] = {"multi": 3.0, "keyword": 3.0, "roman": 2.3, "single": 2.0,
                              "paren": 1.6, "letter": 1.4}[kind]
            if kind in ("single", "paren", "letter", "roman") and self._in_list_run(ln):
                f["list_run"] = -LIST_RUN_PENALTY
        elif NUM_ONLY_RE.match(t):
            f["numbering"] = 1.0
        if norm_key(rest).strip() and rest.strip(" :.").lower() in STANDARD_HEADINGS:
            f["standard_heading"] = 2.5
        return f

    @staticmethod
    def _score_length(t: str) -> Dict[str, float]:
        n, nw = len(t), len(t.split())
        if nw > HEADER_MAX_WORDS:
            return {"length": -2.0}
        return {"length": 0.7 if n <= 60 else 0.3 if n <= 100 else -1.5 if n <= 160 else -4.0}

    @staticmethod
    def _score_punctuation(ln: TextLine, t: str, num: Optional[Tuple[str, int, str]],
                           letters: List[str], f: Dict[str, float]) -> bool:
        hard = False
        if t.endswith(SENTENCE_END) and not (num and len(t) < 5):
            f["ends_sentence"] = -2.0
        elif t.endswith(":"):
            f["ends_colon"] = -0.5
        if letters and t[0].isalpha() and t[0].islower():
            if ln.ph == "title":                 # "iPhone 17 launch" is a legit title
                f["lower_start"] = -0.5
            else:
                f["lower_start"] = -2.5
                hard = True
        return hard

    def _score_rejects(self, ln: TextLine, t: str, f: Dict[str, float]) -> bool:
        hard = False
        r = ln.font_size / self.body if self.body else 1.0
        if (ln.is_bullet or BULLET_RE.match(t)) and not parse_numbering(t):
            f["bullet"] = -3.0
            hard = hard or r < 1.2
        if ln.indent > 0:
            f["indented"] = -2.0
            hard = hard or r < 1.2
        if CAPTION_RE.match(t):
            f["caption"] = -3.0
            hard = hard or r < 1.2
        if TOC_LEADER_RE.search(t):
            f["toc_leader"] = -6.0
            hard = True
        if URL_RE.search(t):
            f["url"] = -3.0
        if ln.is_mono:
            f["monospace"] = -3.0
        if ln.in_table:
            f["in_table"] = -3.0
        sym = sum(1 for c in t if not c.isalnum() and not c.isspace()) / max(len(t), 1)
        if sym > 0.35:
            f["symbols"] = -2.0
        return hard

    def _score_geometry(self, ln: TextLine) -> Dict[str, float]:
        f: Dict[str, float] = {}
        n = len(ln.text)
        r = ln.font_size / self.body if self.body else 1.0
        if ln.x1 >= self.right - 0.5 * self.body and r < 1.2 and n > 40:
            f["fills_line"] = -1.5
        centre = (ln.x0 + ln.x1) / 2
        if abs(centre - ln.slide_width / 2) < 0.03 * ln.slide_width and (ln.x1 - ln.x0) < 0.8 * self.text_width:
            f["centered"] = 0.5
        return f

    def _score_position(self, ln: TextLine) -> Dict[str, float]:
        f: Dict[str, float] = {}
        if ln.gap_above is None:
            f["first_on_slide"] = 1.8
        else:
            ratio = ln.gap_above / self.median_gap
            f["space_before"] = 1.0 if ratio >= 2.0 else 0.5 if ratio >= 1.4 else 0.0
        if ln.y_top <= TOP_OF_SLIDE_RATIO * ln.slide_height:
            f["near_top_of_slide"] = 0.8
        if ln.gap_below is not None and ln.gap_below / self.median_gap >= 1.4:
            f["space_after"] = 0.5
        return f

    def _score_color(self, ln: TextLine) -> Dict[str, float]:
        """Reward the deck-wide header colour - but only if it is not simply
        the body colour (otherwise every line would match)."""
        if (self.doc_header_color and self.doc_header_color != self.body_color
                and ln.color == self.doc_header_color):
            return {"header_color_match": 1.5}
        return {}

    def _score_slide_title(self, ln: TextLine) -> Dict[str, float]:
        if self.doc.is_deck and self.slide_title.get(ln.slide_number) == ln.span[0]:
            return {"slide_title": 2.0}
        return {}

    def _in_list_run(self, ln: TextLine) -> bool:
        def num_of(l: Optional[TextLine]) -> Optional[str]:
            if l is None:
                return None
            m = SINGLE_NUM_RE.match(l.text) or ROMAN_RE.match(l.text) or LETTER_RE.match(l.text)
            return m.group(1) if m else None
        if num_of(ln) is None:
            return False
        return (num_of(self.prev_line.get(ln.span[0])) is not None
                or num_of(self.next_line.get(ln.span[1])) is not None)

    # ------------------------------------------------------- slide handling
    def _pick_slide_titles(self, lines: List[TextLine]) -> Dict[int, int]:
        """slide -> span[0] of its best title line (title placeholder first,
        then largest font, then highest on the slide)."""
        best: Dict[int, Tuple[int, float, float, int]] = {}
        for l in lines:
            if not any(c.isalpha() for c in l.text) or l.is_mono:
                continue
            is_ph = l.ph == "title"
            if not is_ph:
                if (l.y_top > 0.35 * l.slide_height or l.is_bullet or l.indent > 0
                        or l.in_table or BULLET_RE.match(l.text) or CAPTION_RE.match(l.text)
                        or not (l.font_size / self.body >= 1.05)):
                    continue
            key = (1 if is_ph else 0, round(l.font_size, 1), -l.y_top)
            if l.slide_number not in best or key > best[l.slide_number][:3]:
                best[l.slide_number] = (*key, l.span[0])
        return {s: v[3] for s, v in best.items()}

    def _slide_safety_net(self, cands: List[HeaderCandidate],
                          accepted: List[HeaderCandidate]) -> List[HeaderCandidate]:
        have = {c.line.slide_number for c in accepted}
        out: List[HeaderCandidate] = []
        for c in cands:
            s = c.line.slide_number
            if s in have or self.slide_title.get(s) != c.line.span[0]:
                continue
            if c.score >= self.threshold - 2.5 and not c.hard_reject or "slide_title" in c.features:
                if c.hard_reject and "toc_leader" in c.features:
                    continue
                c.source = "slide-title"
                out.append(c)
                have.add(s)
        return out

    def _one_title_filter(self, new: List[HeaderCandidate],
                          already: Optional[List[HeaderCandidate]] = None) -> List[HeaderCandidate]:
        """On a slide that has a title placeholder, other lines must clear a
        higher bar to become headers too (big stat numbers, quotes, ...)."""
        if not self.doc.is_deck:
            return new
        titled = {c.line.slide_number for c in (already or []) + new if c.line.ph == "title"}
        return [c for c in new
                if c.line.ph == "title" or c.line.slide_number not in titled
                or c.score >= self.threshold + SECOND_HEADER_EXTRA]

    # ------------------------------------------------------ style propagation
    @staticmethod
    def _style(ln: TextLine) -> Tuple[float]:
        """A line's 'style' for propagation = its font size only."""
        return (round(ln.font_size * 2) / 2,)

    def _propagate(self, cands: List[HeaderCandidate],
                   accepted: List[HeaderCandidate]) -> List[HeaderCandidate]:
        confident = [c for c in accepted if c.score >= self.threshold + 1.5]
        styles = {self._style(c.line) for c in confident
                  if self._style(c.line)[0] / self.body >= MIN_FONT_RATIO_FOR_HEADER}
        out: List[HeaderCandidate] = []
        acc = {id(c) for c in accepted}
        for c in cands:
            if id(c) in acc or c.hard_reject:
                continue
            ln = c.line
            if self._style(ln) not in styles:
                continue
            if (c.score < self.threshold - 1.8
                    or len(ln.text) > HEADER_MAX_CHARS
                    or len(ln.text.split()) > HEADER_MAX_WORDS):
                continue
            if ln.text.endswith(SENTENCE_END + (":",)) or ln.in_table:
                continue
            c.source = "propagated"
            out.append(c)
        return out

    # ---------------------------------------------------------------- levels
    def _assign_levels(self, accepted: List[HeaderCandidate]) -> List[int]:
        if not accepted:
            return []
        # Cluster font sizes (tolerance 0.6 pt); bold/italic/colour don't matter.
        sizes = sorted({c.line.font_size for c in accepted}, reverse=True)
        cluster: Dict[float, int] = {}
        cid = 0
        for i, s in enumerate(sizes):
            if i and sizes[i - 1] - s > 0.6:
                cid += 1
            cluster[s] = cid

        def style(c: HeaderCandidate) -> int:
            return cluster[c.line.font_size]

        styles = sorted({style(c) for c in accepted})
        rank = {s: i + 1 for i, s in enumerate(styles)}
        votes: Dict[int, List[int]] = defaultdict(list)
        for c in accepted:
            lvl = c.bookmark_level or c.number_depth or c.level_hint
            if lvl:
                votes[style(c)].append(lvl)
        voted = {st: round(statistics.median(v)) for st, v in votes.items()}
        has_numbered = bool(voted)
        std_keys = {norm_key(h) for h in STANDARD_HEADINGS}

        def relative_level(st: int) -> int:
            if not voted:
                return rank[st]
            larger = [v for v in voted if v < st]
            if not larger:
                return max(min(voted.values()) - 1, 1)
            return voted[max(larger)] + 1

        raw: List[int] = []
        for c in accepted:
            st = style(c)
            std = norm_key(c.line.text) in std_keys and not c.number_depth
            if c.bookmark_level:
                lvl = c.bookmark_level
            elif c.number_depth:
                lvl = c.number_depth
            elif c.level_hint:
                lvl = c.level_hint
            elif st in voted:
                lvl = voted[st]
            elif std and has_numbered:
                lvl = min(voted.values())
            else:
                lvl = relative_level(st)
            raw.append(min(max(lvl, 0), 6))

        mapping = {v: i + 1 for i, v in enumerate(sorted(set(raw)))}   # consecutive 1..n
        return [mapping[v] for v in raw]


# ============================================================================
# 4. Pipeline
# ============================================================================


class _SlideCtx:
    """Per-slide lookups needed to resolve inherited text properties."""

    def __init__(self, prs, slide) -> None:
        master = slide.slide_layout.slide_master
        self.txstyles = master._element.find(qn("p:txStyles"))
        self.default_text_style = prs.part._element.find(qn("p:defaultTextStyle"))


class PPTXSectionizer:
    def __init__(self, detector: Optional[HeuristicHeaderDetector] = None,
                 skip_tables: bool = True, deck_mode: Optional[bool] = None,
                 use_sections: bool = True, skip_hidden: bool = False) -> None:
        self.detector = detector or HeuristicHeaderDetector()
        self.skip_tables = skip_tables
        self.deck_mode = deck_mode
        self.use_sections = use_sections
        self.skip_hidden = skip_hidden
        self.doc = DocInfo()
        self.flat: List[Section] = []

    def process(self, path: str, include_notes: bool = True) -> List[Section]:
        with tempfile.TemporaryDirectory() as tmp:
            path = self._ensure_pptx(path, tmp)
            lines, self.doc = self._extract_lines(path)
        if not lines:
            return []
        self._mark_noise(lines)
        candidates = self.detector.detect(lines, self.doc)
        self.flat = self._build_sections(candidates, lines)
        self._finish_sections(self.flat, include_notes)
        return self._nest(self.flat)

    # ------------------------------------------------------------ input file
    @staticmethod
    def _ensure_pptx(path: str, tmp: str) -> str:
        ext = Path(path).suffix.lower()
        if ext in (".pptx", ".pptm"):
            return path
        if ext == ".potx":
            raise SystemExit("Templates (.potx) are not supported - save as .pptx first.")
        exe = shutil.which("soffice") or shutil.which("libreoffice")
        if ext in (".ppt", ".pps", ".odp") and exe:
            subprocess.run([exe, "--headless", "--convert-to", "pptx", "--outdir", tmp, path],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            out = Path(tmp) / (Path(path).stem + ".pptx")
            if out.exists():
                return str(out)
        raise SystemExit(f"Cannot read {path!r}: need .pptx (or LibreOffice installed for .ppt/.odp).")

    # ------------------------------------------------------------ extraction
    def _extract_lines(self, path: str) -> Tuple[List[TextLine], DocInfo]:
        prs = Presentation(path)
        doc = DocInfo(n_slides=len(prs.slides))
        doc.is_deck = True if self.deck_mode is None else bool(self.deck_mode)
        W, H = prs.slide_width / EMU_PER_PT, prs.slide_height / EMU_PER_PT

        sec_names, slide_sec = self._read_pptx_sections(prs) if self.use_sections else ([], {})
        doc.sections = sec_names
        emitted_sections: set = set()

        all_lines: List[TextLine] = []
        for sno, slide in enumerate(prs.slides, start=1):
            if slide._element.get("show") == "0":
                doc.hidden.append(sno)
                if self.skip_hidden:
                    continue
            if slide.has_notes_slide:
                try:
                    txt = clean_text(slide.notes_slide.notes_text_frame.text)
                except Exception:
                    txt = ""
                if txt:
                    doc.notes[sno] = txt

            sec_i = slide_sec.get(sno)
            if sec_i is not None and sec_i not in emitted_sections:
                emitted_sections.add(sec_i)
                all_lines.append(TextLine(
                    text=sec_names[sec_i], font_size=1000.0, is_bold=True, slide_number=sno,
                    y_top=0.0, y_bottom=0.0, slide_width=W, slide_height=H, virtual=True))

            ctx = _SlideCtx(prs, slide)
            hint = 1 if LAYOUT_SECTION_RE.match(slide.slide_layout.name or "") else None
            blocks: List[dict] = []
            self._collect(slide.shapes, (1.0, 1.0, 0.0, 0.0), blocks)
            for b in self._order_blocks(blocks):
                before = len(all_lines)
                self._emit_block(b, ctx, sno, W, H, all_lines)
                if hint:
                    for l in all_lines[before:]:
                        if l.ph == "title":
                            l.layout_hint = hint
        for i, l in enumerate(all_lines):
            l.idx = i
            l.span = (i, i)
        return all_lines, doc

    @staticmethod
    def _read_pptx_sections(prs) -> Tuple[List[str], Dict[int, int]]:
        """PowerPoint 'sections' (named slide groups) -> (names, slide_no -> section index)."""
        root = prs.part._element
        id_to_no = {int(e.get("id")): i for i, e in enumerate(root.xpath("p:sldIdLst/p:sldId"), 1)}
        names: List[str] = []
        slide_sec: Dict[int, int] = {}
        for sec in root.iter(f"{{{P14_NS}}}section"):
            name = clean_text(sec.get("name") or "")
            ids = [int(e.get("id")) for e in sec.iter(f"{{{P14_NS}}}sldId")]
            if not name or not ids:
                continue
            names.append(name)
            for sid in ids:
                if sid in id_to_no:
                    slide_sec[id_to_no[sid]] = len(names) - 1
        return names, slide_sec

    # ---- shape walking ------------------------------------------------------
    @staticmethod
    def _group_xf(grp, xf: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
        """Compose a group's child->parent transform onto xf (all in EMU)."""
        sx, sy, tx, ty = xf
        found = grp._element.xpath("p:grpSpPr/a:xfrm")
        if not found:
            return xf
        x = found[0]
        off, ext, choff, chext = (x.find(qn(f"a:{n}")) for n in ("off", "ext", "chOff", "chExt"))
        if None in (off, ext, choff, chext):
            return xf
        ox, oy = int(off.get("x")), int(off.get("y"))
        ex, ey = int(ext.get("cx")), int(ext.get("cy"))
        cx, cy = int(choff.get("x")), int(choff.get("y"))
        cex, cey = int(chext.get("cx")) or 1, int(chext.get("cy")) or 1
        kx, ky = ex / cex, ey / cey
        return (sx * kx, sy * ky, sx * (ox - cx * kx) + tx, sy * (oy - cy * ky) + ty)

    @staticmethod
    def _ph_kind(sh) -> str:
        try:
            if not sh.is_placeholder:
                return ""
            t = sh.placeholder_format.type
        except Exception:
            return ""
        if t in (PP_PLACEHOLDER.TITLE, PP_PLACEHOLDER.CENTER_TITLE, PP_PLACEHOLDER.VERTICAL_TITLE):
            return "title"
        if t == PP_PLACEHOLDER.SUBTITLE:
            return "subtitle"
        if t in (PP_PLACEHOLDER.BODY, PP_PLACEHOLDER.OBJECT, PP_PLACEHOLDER.VERTICAL_BODY,
                 PP_PLACEHOLDER.VERTICAL_OBJECT):
            return "body"
        if t == PP_PLACEHOLDER.FOOTER:
            return "footer"
        if t == PP_PLACEHOLDER.DATE:
            return "date"
        if t == PP_PLACEHOLDER.SLIDE_NUMBER:
            return "slide_number"
        return "other"

    def _collect(self, shapes, xf, blocks: List[dict]) -> None:
        for sh in shapes:
            try:
                is_group = sh.shape_type == MSO_SHAPE_TYPE.GROUP
            except Exception:
                is_group = False
            if is_group:
                self._collect(sh.shapes, self._group_xf(sh, xf), blocks)
                continue
            rot = abs(getattr(sh, "rotation", 0.0) or 0.0) % 180
            if 45 < rot < 135:                              # rotated text is dropped (as in the PDF)
                continue
            sx, sy, tx, ty = xf
            left = ((sh.left or 0) * sx + tx) / EMU_PER_PT
            top = ((sh.top or 0) * sy + ty) / EMU_PER_PT
            w = (sh.width or 0) * sx / EMU_PER_PT
            h = (sh.height or 0) * sy / EMU_PER_PT
            if getattr(sh, "has_table", False) and sh.has_table:
                blocks.append(dict(kind="table", shape=sh, left=left, top=top, w=w, h=h,
                                   ph=self._ph_kind(sh), sx=sx / EMU_PER_PT, sy=sy / EMU_PER_PT))
            elif getattr(sh, "has_text_frame", False) and sh.has_text_frame:
                body = sh._element.find(qn("p:txBody"))
                bp = body.find(qn("a:bodyPr")) if body is not None else None
                if bp is not None and bp.get("vert") not in (None, "horz"):
                    continue                                # vertical text
                blocks.append(dict(kind="frame", shape=sh, left=left, top=top, w=w, h=h,
                                   ph=self._ph_kind(sh)))

    @staticmethod
    def _order_blocks(blocks: List[dict]) -> List[dict]:
        """Titles first, then top-to-bottom rows, left-to-right inside a row."""
        titles = sorted((b for b in blocks if b["ph"] == "title"), key=lambda b: (b["top"], b["left"]))
        rest = sorted((b for b in blocks if b["ph"] != "title"), key=lambda b: (b["top"], b["left"]))
        ordered: List[dict] = []
        row: List[dict] = []
        for b in rest:
            if row and b["top"] - row[0]["top"] > 12.0:
                ordered += sorted(row, key=lambda x: x["left"])
                row = []
            row.append(b)
        ordered += sorted(row, key=lambda x: x["left"])
        return titles + ordered

    # ---- inherited text properties -----------------------------------------
    @staticmethod
    def _base_ph(node):
        try:
            return getattr(node, "_base_placeholder", None)
        except Exception:
            return None

    def _chain(self, p_el, shape, ctx: _SlideCtx, ph: str, lvl: int) -> List[Any]:
        """Ordered list of lvlNpPr-like elements, most specific first:
        paragraph -> shape lstStyle -> layout ph -> master ph -> master txStyles
        -> presentation defaultTextStyle."""
        chain: List[Any] = []
        tag = qn(f"a:lvl{lvl + 1}pPr")

        def add(container) -> None:
            if container is not None:
                e = container.find(tag)
                if e is not None:
                    chain.append(e)

        pPr = p_el.find(qn("a:pPr"))
        if pPr is not None:
            chain.append(pPr)
        node, hops = shape, 0
        while node is not None and hops < 4:
            el = getattr(node, "_element", None)
            tx = el.find(qn("p:txBody")) if el is not None else None
            if tx is not None:
                add(tx.find(qn("a:lstStyle")))
            node = self._base_ph(node)
            hops += 1
        if ctx.txstyles is not None:
            key = {"title": "p:titleStyle", "subtitle": "p:bodyStyle", "body": "p:bodyStyle"}.get(ph, "p:otherStyle")
            add(ctx.txstyles.find(qn(key)))
        add(ctx.default_text_style)
        return chain

    @staticmethod
    def _chain_attr(chain, name: str, on_def: bool = True) -> Optional[str]:
        for e in chain:
            node = e.find(qn("a:defRPr")) if on_def else e
            if node is not None and node.get(name) is not None:
                return node.get(name)
        return None

    @staticmethod
    def _fill_str(parent) -> str:
        if parent is None:
            return ""
        fill = parent.find(qn("a:solidFill"))
        if fill is None:
            return ""
        c = fill[0] if len(fill) else None
        if c is None:
            return ""
        val = c.get("val") or ""
        return ("rgb:" if c.tag == qn("a:srgbClr") else "scheme:") + val

    def _chain_color(self, chain) -> str:
        for e in chain:
            col = self._fill_str(e.find(qn("a:defRPr")))
            if col:
                return col
        return ""

    @staticmethod
    def _chain_bullet(chain) -> bool:
        for e in chain:
            if e.find(qn("a:buNone")) is not None:
                return False
            if any(e.find(qn(f"a:{b}")) is not None for b in ("buChar", "buAutoNum", "buBlip")):
                return True
        return False

    def _bodypr_attr(self, shape, name: str) -> Optional[str]:
        node, hops = shape, 0
        while node is not None and hops < 4:
            el = getattr(node, "_element", None)
            tx = el.find(qn("p:txBody")) if el is not None else None
            bp = tx.find(qn("a:bodyPr")) if tx is not None else None
            if bp is not None and bp.get(name) is not None:
                return bp.get(name)
            node = self._base_ph(node)
            hops += 1
        return None

    def _para_info(self, p_el, shape, ctx: _SlideCtx, ph: str, scale: float) -> Optional[dict]:
        pPr = p_el.find(qn("a:pPr"))
        lvl = int(pPr.get("lvl", 0)) if pPr is not None else 0
        chain = self._chain(p_el, shape, ctx, ph, lvl)
        parts: List[str] = []
        size_w: Counter = Counter()
        color_w: Counter = Counter()
        bold_c = ital_c = mono_c = total = 0
        font_name = ""
        for ch in p_el:
            if ch.tag == qn("a:br"):
                parts.append(" ")
                continue
            if ch.tag not in (qn("a:r"), qn("a:fld")):
                continue
            t_el = ch.find(qn("a:t"))
            text = (t_el.text or "") if t_el is not None else ""
            parts.append(text)
            n = len(text.strip())
            if not n:
                continue
            rPr = ch.find(qn("a:rPr"))
            sz = (rPr.get("sz") if rPr is not None else None) or self._chain_attr(chain, "sz")
            size = (int(sz) / 100.0 if sz else DEFAULT_FONT_PT) * scale
            b = (rPr.get("b") if rPr is not None else None) or self._chain_attr(chain, "b")
            i = (rPr.get("i") if rPr is not None else None) or self._chain_attr(chain, "i")
            lat = rPr.find(qn("a:latin")) if rPr is not None else None
            fn = (lat.get("typeface") if lat is not None else "") or ""
            if not fn:
                for e in chain:
                    d = e.find(qn("a:defRPr"))
                    l2 = d.find(qn("a:latin")) if d is not None else None
                    if l2 is not None and l2.get("typeface"):
                        fn = l2.get("typeface")
                        break
            col = self._fill_str(rPr) or self._chain_color(chain)
            total += n
            size_w[round(size, 1)] += n
            bold_c += n if (b in ("1", "true") or BOLD_FONT_RE.search(fn)) else 0
            ital_c += n if i in ("1", "true") else 0
            mono_c += n if MONO_FONT_RE.search(fn) else 0
            font_name = font_name or fn
            if col:
                color_w[col] += n
        text = clean_text("".join(parts))
        if not text or not total:
            return None
        return dict(
            text=text, size=size_w.most_common(1)[0][0],
            bold=bold_c / total >= 0.6, italic=ital_c / total >= 0.6, mono=mono_c / total >= 0.6,
            color=color_w.most_common(1)[0][0] if color_w else "", font=font_name,
            indent=lvl, is_bullet=self._chain_bullet(chain),
            algn=self._chain_attr(chain, "algn", on_def=False) or "l")

    # ---- line emission -------------------------------------------------------
    def _emit_block(self, b: dict, ctx: _SlideCtx, sno: int, W: float, H: float,
                    out: List[TextLine]) -> None:
        sh, ph = b["shape"], b["ph"]
        if b["kind"] == "table":
            tbl = sh.table
            col_w = [c.width * b["sx"] for c in tbl.columns]
            row_h = [r.height * b["sy"] for r in tbl.rows]
            y = b["top"]
            for ri, row in enumerate(tbl.rows):
                x = b["left"]
                for ci, cell in enumerate(row.cells):
                    if not cell.is_spanned:
                        paras = list(cell.text_frame._txBody.findall(qn("a:p")))
                        self._emit_frame(paras, None, ctx, "", (x, y, col_w[ci], row_h[ri]),
                                         sh.shape_id, self.skip_tables, (sh.shape_id, ri),
                                         sno, W, H, out)
                    x += col_w[ci]
                y += row_h[ri]
            return
        paras = list(sh._element.find(qn("p:txBody")).findall(qn("a:p")))
        self._emit_frame(paras, sh, ctx, ph, (b["left"], b["top"], b["w"], b["h"]),
                         sh.shape_id, False, None, sno, W, H, out)

    def _emit_frame(self, paras, shape, ctx: _SlideCtx, ph: str, box, shape_id: int,
                    in_table: bool, row_key, sno: int, W: float, H: float,
                    out: List[TextLine]) -> None:
        left, top, w, h = box
        ins = {"lIns": 7.2, "tIns": 3.6, "rIns": 7.2, "bIns": 3.6}
        anchor, scale = "t", 1.0
        if shape is not None:
            for k in ins:
                v = self._bodypr_attr(shape, k)
                if v is not None:
                    ins[k] = int(v) / EMU_PER_PT
            anchor = self._bodypr_attr(shape, "anchor") or "t"
            bp = shape._element.find(qn("p:txBody")).find(qn("a:bodyPr"))
            na = bp.find(qn("a:normAutofit")) if bp is not None else None
            if na is not None and na.get("fontScale"):
                scale = int(na.get("fontScale")) / 100000.0

        infos = [i for i in (self._para_info(p, shape, ctx, ph, scale) for p in paras) if i]
        if not infos:
            return
        avail = max(w - ins["lIns"] - ins["rIns"], 1.0)
        heights: List[float] = []
        for inf in infos:
            ind = inf["indent"] * LEVEL_INDENT_PT + (LEVEL_INDENT_PT if inf["is_bullet"] else 0.0)
            room = max(avail - ind, 1.0)
            est = len(inf["text"]) * inf["size"] * CHAR_WIDTH_EM
            inf["ind"], inf["est"] = ind, min(est, room)
            heights.append(max(1, math.ceil(est / room)) * inf["size"] * LINE_HEIGHT_EM)

        y = top + ins["tIns"]
        slack = max(h - ins["tIns"] - ins["bIns"] - sum(heights), 0.0)
        y += slack / 2 if anchor == "ctr" else slack if anchor == "b" else 0.0

        layout_noise = ph in ("footer", "date", "slide_number")
        for inf, hh in zip(infos, heights):
            if inf["algn"] == "ctr":
                x0 = left + ins["lIns"] + (avail - inf["est"]) / 2
            elif inf["algn"] == "r":
                x0 = left + ins["lIns"] + avail - inf["est"]
            else:
                x0 = left + ins["lIns"] + inf["ind"]
            out.append(TextLine(
                text=inf["text"], font_size=inf["size"], is_bold=inf["bold"], slide_number=sno,
                y_top=y, y_bottom=y + hh, x0=x0, x1=x0 + inf["est"],
                slide_width=W, slide_height=H, font_name=inf["font"], is_mono=inf["mono"],
                is_italic=inf["italic"], color=inf["color"], in_table=in_table,
                is_noise=layout_noise, ph=ph, is_bullet=inf["is_bullet"], indent=inf["indent"],
                shape_id=shape_id, row_key=row_key if in_table else None))
            y += hh

    # -------------------------------------------------------------- noise
    def _mark_noise(self, lines: List[TextLine]) -> None:
        n = self.doc.n_slides
        sig = lambda l: re.sub(r"\d+", "#", clean_text(l.text).lower())  # noqa: E731
        slides_by_sig: Dict[str, set] = defaultdict(set)
        for l in lines:
            if not l.virtual:
                slides_by_sig[sig(l)].add(l.slide_number)
        for l in lines:
            if l.virtual or l.is_noise:
                continue
            in_band = l.y_top < 0.09 * l.slide_height or l.y_bottom > 0.91 * l.slide_height
            if not in_band:
                continue
            if PAGE_NUM_RE.match(l.text.strip()):
                l.is_noise = True
            elif n >= 3 and len(slides_by_sig[sig(l)]) >= max(3, 0.4 * n):
                l.is_noise = True

    # ------------------------------------------------------------ sections
    @staticmethod
    def _render(l: TextLine) -> str:
        prefix = "  " * l.indent + ("- " if l.is_bullet else "")
        return prefix + l.text

    def _build_sections(self, candidates: List[Tuple[HeaderCandidate, int]],
                        lines: List[TextLine]) -> List[Section]:
        visible = [l for l in lines if not l.virtual]
        if not candidates:
            text = "\n".join(self._render(l) for l in visible if not l.is_noise)
            return [Section("Document", 1, text, 1, self.doc.n_slides)]
        starts = {c.line.span[0]: (c, lvl) for c, lvl in candidates}
        skip: set = set()
        for c, _ in candidates:
            skip.update(range(c.line.span[0] + 1, c.line.span[1] + 1))

        class Buf:                                   # joins table cells of one row with " | "
            def __init__(self) -> None:
                self.rows: List[str] = []
                self.key = None

            def add(self, l: TextLine, render) -> None:
                if l.in_table and l.row_key is not None and l.row_key == self.key and self.rows:
                    self.rows[-1] += " | " + l.text
                else:
                    self.rows.append(render(l))
                self.key = l.row_key if l.in_table else None

            def text(self) -> str:
                return "\n".join(self.rows).strip()

        sections: List[Section] = []
        cur: Optional[Section] = None
        buf, pre = Buf(), Buf()

        for l in lines:
            if l.idx in skip:
                continue
            if l.idx in starts:
                c, lvl = starts[l.idx]
                title = c.line.text
                key = norm_key(CONT_RE.sub("", title))
                if (self.doc.is_deck and cur is not None and c.source != "pptx-section"
                        and key and key == norm_key(CONT_RE.sub("", cur.title))):
                    continue                          # "Topic (cont.)" slide: same section
                if cur is not None:
                    cur.content = buf.text()
                if cur is None and pre.rows:
                    sections.append(Section("Preamble", 1, pre.text(), 1))
                cur = Section(title, lvl, "", l.slide_number)
                sections.append(cur)
                buf = Buf()
            elif l.virtual or l.is_noise:
                continue
            elif cur is None:
                pre.add(l, self._render)
            else:
                buf.add(l, self._render)
        if cur is not None:
            cur.content = buf.text()
        return sections

    def _finish_sections(self, flat: List[Section], include_notes: bool) -> None:
        """slide_end = slide before the next section starts; attach speaker notes."""
        for i, s in enumerate(flat):
            nxt = flat[i + 1].slide_start if i + 1 < len(flat) else self.doc.n_slides + 1
            s.slide_end = max(nxt - 1, s.slide_start) if nxt > s.slide_start else s.slide_start
        if not include_notes:
            return
        for sno in sorted(self.doc.notes):
            owner = None
            for s in flat:
                if s.slide_start <= sno:
                    owner = s
            owner = owner or (flat[0] if flat else None)
            if owner is not None:
                owner.notes = (owner.notes + "\n" if owner.notes else "") + f"[slide {sno}] {self.doc.notes[sno]}"

    @staticmethod
    def _nest(flat: List[Section]) -> List[Section]:
        import copy
        flat = [copy.copy(s) for s in flat]
        roots: List[Section] = []
        stack: List[Section] = []
        for s in flat:
            s.subsections = []
            while stack and stack[-1].level >= s.level:
                stack.pop()
            (stack[-1].subsections if stack else roots).append(s)
            stack.append(s)
        return roots


# ============================================================================
# 5. Helpers / CLI
# ============================================================================


def print_tree(sections: List[Section], depth: int = 0) -> None:
    for s in sections:
        rng = f"slide {s.slide_start}" if s.slide_start == s.slide_end else f"slides {s.slide_start}-{s.slide_end}"
        print(f"{'  ' * depth}[L{s.level}] {s.title}  ({rng})")
        print_tree(s.subsections, depth + 1)


def to_dict(s: Section) -> dict:
    return asdict(s)


def main() -> None:
    ap = argparse.ArgumentParser(description="Detect section headers in a PowerPoint file")
    ap.add_argument("pptx")
    ap.add_argument("--json", help="write the section tree to this JSON file")
    ap.add_argument("--debug", action="store_true", help="show scores and borderline lines")
    ap.add_argument("--threshold", type=float, default=3.0, help="lower = more headers (default 3.0)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--deck", action="store_true", help="force slide-deck mode (default)")
    g.add_argument("--no-deck", action="store_true", help="disable slide-deck mode (prose-style merging)")
    ap.add_argument("--body-size", type=float, default=None, help="override body font size (pt)")
    ap.add_argument("--no-sections", action="store_true", help="ignore PowerPoint sections")
    ap.add_argument("--no-notes", action="store_true", help="don't attach speaker notes")
    ap.add_argument("--skip-hidden", action="store_true", help="ignore hidden slides")
    a = ap.parse_args()

    det = HeuristicHeaderDetector(body_font_size=a.body_size, threshold=a.threshold)
    sec = PPTXSectionizer(det, deck_mode=False if a.no_deck else True,
                          use_sections=not a.no_sections, skip_hidden=a.skip_hidden)
    tree = sec.process(a.pptx, include_notes=not a.no_notes)
    print_tree(tree)

    if a.debug:
        print(f"\n# body font ~{det.body}pt | deck mode: {sec.doc.is_deck} | "
              f"pptx sections: {len(sec.doc.sections)} | slides: {sec.doc.n_slides} | "
              f"hidden: {sec.doc.hidden}", file=sys.stderr)
        if det.borderline:
            print("# Borderline lines (rejected, close to threshold):", file=sys.stderr)
            for c in det.borderline:
                print(f"   slide {c.line.slide_number} score={c.score:.1f} {c.line.text[:80]!r}",
                      file=sys.stderr)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump([to_dict(s) for s in tree], fh, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()