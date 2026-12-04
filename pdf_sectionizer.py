#!/usr/bin/env python3
"""
pdf_sectionizer.py - robust section-header detection for PDFs (papers, books,
lecture notes, slide decks, multi-column layouts).

Detection pipeline
------------------
 1. Extract words -> real lines (y-clustering, not "style changed = new line"),
    two-column reading order, rotated text and table cells flagged.
 2. Remove noise: running headers/footers, page numbers.
 3. Merge wrapped titles ("Deep Learning for" / "Image Classification") and
    detached numbers ("2.1" / "Background").
 4. Score every line with weighted signals grouped into small, named helpers:
        _score_font_size      size, max-size-on-page
        _score_text_style     caps, title-case
        _score_numbering      numbering, list-run, standard heading
        _score_length         text length
        _score_punctuation    sentence-end / colon / lowercase start
        _score_rejects        bullet, caption, TOC, URL, mono, table, symbols
        _score_geometry       fills line, centred
        _score_position       first-on-page, near-top, space before/after
        _score_color          matches the document's header colour
        _score_bookmark       PDF outline / bookmark match
        _score_slide_title    per-slide title safety net
 5. Accept lines above threshold, then RECOVER missed headers by style
    propagation (same font size as confident headers) and, for slide decks, a
    "one title per slide" safety net.
 6. Assign levels: PDF bookmark level > numbering depth (1.2.3) >
    learned style->level map > font-size rank.
 7. Build a nested Section tree (content before first header is kept).

Header selection criteria
-------------------------
 * **Highest font size on the page.** A line tied for the largest text on its
   page is rewarded (signal ``max_size_on_page``).
 * **Top of the page.** ~90 % of headers begin near the top, so the
   ``first_on_page`` and ``near_top_of_page`` signals are weighted strongly.
 * **Bold / italic / normal are all acceptable.** None of them is rewarded or
   penalised; a non-bold large-font line at the top of a page is treated the
   same as a bold one.
 * **Document-wide consistent colour.** Every header in the document shares the
   same colour. We learn that colour from the max-size line on each page and
   reward lines that match it (signal ``header_color_match``).
 * **No 2- or 3-character lines.** Anything shorter than ``HEADER_MIN_CHARS``
   is hard-rejected.
 * **Headers must contain at least some letters.** A pure-numeric line with no
   numbering fragment is hard-rejected.

Usage:  python pdf_sectionizer.py lecture2.pdf [--debug] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple

import pdfplumber

# ============================================================================
# Constants
# ============================================================================

HEADER_MIN_CHARS = 4           # never accept a header shorter than this
HEADER_MAX_CHARS = 100
HEADER_MAX_WORDS = 12
MIN_FONT_RATIO_FOR_HEADER = 1.04
TOP_OF_PAGE_RATIO = 0.25       # y_top within this fraction of page height = "near top"

# Penalty for being a confirmed list item (e.g. "1. ...", "2. ...") that runs
# against a previous or next numbered item.
LIST_RUN_PENALTY = 2.5

# Accepting / borderline band for "score" -> accepted.
BORDERLINE_BAND = 1.2

# ============================================================================
# 1. Data structures
# ============================================================================


@dataclass
class TextLine:
    """A horizontally-clustered group of words on a single page."""
    text: str
    font_size: float
    is_bold: bool
    page_number: int
    y_top: float
    y_bottom: float = 0.0
    x0: float = 0.0
    x1: float = 0.0
    page_width: float = 612.0
    page_height: float = 792.0
    font_name: str = ""
    is_mono: bool = False
    is_italic: bool = False
    color: str = ""              # normalised "non_stroking_color" string
    in_table: bool = False
    is_noise: bool = False
    gap_above: Optional[float] = None
    gap_below: Optional[float] = None
    idx: int = -1
    span: Tuple[int, int] = (-1, -1)


@dataclass
class HeaderCandidate:
    line: TextLine
    features: Dict[str, float]
    score: float = 0.0
    hard_reject: bool = False
    number_depth: int = 0
    bookmark_level: Optional[int] = None
    source: str = "score"               # score | propagated | slide-title | bookmark


@dataclass
class Section:
    title: str
    level: int
    content: str
    page_start: int
    page_end: int = 0
    subsections: List["Section"] = field(default_factory=list)


@dataclass
class DocInfo:
    n_pages: int = 0
    is_deck: bool = False
    outline: List[Tuple[int, str]] = field(default_factory=list)  # PDF bookmarks


# ============================================================================
# 2. Text helpers / regexes
# ============================================================================

_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u200e\u200f\u00ad\ufeff"), None)


def clean_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).translate(_ZERO_WIDTH)
    return re.sub(r"\s+", " ", s).strip()


def norm_key(s: str) -> str:
    """Aggressive normalisation for comparisons (letters+digits only)."""
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", s).lower())


def normalize_color(c: Any) -> str:
    """Make pdfplumber's non_stroking_color hashable & comparable."""
    if c is None:
        return ""
    if isinstance(c, (tuple, list)):
        return "rgb(" + ",".join(f"{float(v):.3f}" for v in c) + ")"
    return str(c)


BOLD_FONT_RE = re.compile(
    r"(bold|black|heavy|semibold|demibold|demi|extrabold|ultrabold"
    r"|(?<![a-z])(bd|blk|medi)(?![a-z])|^cm(ss|r|tt)?bx?\d|^cmb)", re.I)
ITALIC_FONT_RE = re.compile(
    r"(italic|oblique|slanted|\bit\.?\b|\bobl\.?\b|\bital)", re.I)
MONO_FONT_RE = re.compile(
    r"(mono|courier|consolas|typewriter|menlo|inconsolata|cmtt|lucidaconsole|sourcecode)", re.I)


def strip_subset(fontname: str) -> str:
    return re.sub(r"^[A-Z]{6}\+", "", fontname or "")


def font_is_bold(fontname: str) -> bool:
    return bool(BOLD_FONT_RE.search(fontname))


def font_is_italic(fontname: str) -> bool:
    return bool(ITALIC_FONT_RE.search(fontname))


def font_is_mono(fontname: str) -> bool:
    return bool(MONO_FONT_RE.search(fontname))


# Numbering / keyword patterns ------------------------------------------------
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
    r"^(?:page\s*)?\d{1,4}(?:\s*(?:of|/)\s*\d{1,4})?$|^[-–—]\s*\d+\s*[-–—]$"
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
        self.unmatched_bookmarks: List[str] = []

    # -------------------------------------------------------------- public API
    def detect(self, lines: List[TextLine], doc: Optional[DocInfo] = None
               ) -> List[Tuple[HeaderCandidate, int]]:
        doc = doc or DocInfo()
        self.doc = doc
        active = [l for l in lines if not l.is_noise]
        if not active:
            return []
        self.page_title: Dict[int, int] = {}
        self._prepare(active)
        merged = self._merge_wrapped(active)
        self.page_title = self._pick_slide_titles(merged) if doc.is_deck else {}

        cands = [self._make_candidate(ln) for ln in merged]
        accepted = [c for c in cands if c.score >= self.threshold and not c.hard_reject]
        accepted_ids = {id(c) for c in accepted}

        if self.propagate_styles:
            for c in self._propagate(cands, accepted):
                accepted.append(c)
                accepted_ids.add(id(c))

        if doc.is_deck and self.slide_safety_net:
            for c in self._slide_safety_net(cands, accepted):
                accepted.append(c)
                accepted_ids.add(id(c))

        self.borderline = [
            c for c in cands
            if id(c) not in accepted_ids and not c.hard_reject
            and c.score >= self.threshold - BORDERLINE_BAND
        ]
        self._report_unmatched_bookmarks(accepted)

        accepted.sort(key=lambda c: c.line.span[0])
        levels = self._assign_levels(accepted)
        return [(c, levels[i]) for i, c in enumerate(accepted)]

    # -------------------------------------------------------------- preparation
    def _prepare(self, lines: List[TextLine]) -> None:
        """Compute body font size, layout anchors, and per-page statistics."""
        self._compute_body_size(lines)
        self._compute_layout_anchors(lines)
        self._compute_vertical_gaps(lines)
        self._compute_neighbours(lines)
        self._compute_page_stats(lines)
        self._compute_bookmarks()

    def _compute_body_size(self, lines: List[TextLine]) -> None:
        if self.body_font_size:
            self.body = self.body_font_size
            return
        w: Counter = Counter()
        for l in lines:
            w[round(l.font_size * 2) / 2] += len(l.text)
        self.body = w.most_common(1)[0][0] if w else 12.0

    def _compute_layout_anchors(self, lines: List[TextLine]) -> None:
        body_lines = [l for l in lines if abs(l.font_size - self.body) <= 0.6 and len(l.text) > 25]
        base = body_lines or lines
        self.left = Counter(round(l.x0) for l in base).most_common(1)[0][0]
        rights = sorted(l.x1 for l in base)
        self.right = rights[int(0.95 * (len(rights) - 1))]
        self.text_width = max(self.right - self.left, 1.0)

    def _compute_vertical_gaps(self, lines: List[TextLine]) -> None:
        by_page: Dict[int, List[TextLine]] = defaultdict(list)
        for l in lines:
            by_page[l.page_number].append(l)
        gaps: List[float] = []
        for pl in by_page.values():
            prev: Optional[TextLine] = None
            for l in pl:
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
            self.prev_line[l.idx] = lines[i - 1] if i and lines[i - 1].page_number == l.page_number else None
            self.next_line[l.idx] = (lines[i + 1] if i + 1 < len(lines)
                                     and lines[i + 1].page_number == l.page_number else None)

    def _compute_page_stats(self, lines: List[TextLine]) -> None:
        """For each page: max font size, and the colour of that max-size line.

        The dominant header colour across the document is derived from these
        per-page colours and used to reward lines that match it.
        """
        self.page_max_size: Dict[int, float] = {}
        page_header_color: Dict[int, str] = {}
        for l in lines:
            if l.is_noise:
                continue
            p = l.page_number
            cur = self.page_max_size.get(p)
            if cur is None or l.font_size > cur:
                self.page_max_size[p] = l.font_size
        for l in lines:
            if l.is_noise or not l.color:
                continue
            p = l.page_number
            max_size = self.page_max_size.get(p, 0.0)
            if max_size > 0 and l.font_size >= max_size - 0.05:
                page_header_color[p] = l.color
        # Document-wide "header colour" = the colour used by most pages for
        # their max-size line. If nothing is conclusive, leave it empty.
        if page_header_color:
            self.doc_header_color = Counter(page_header_color.values()).most_common(1)[0][0]
        else:
            self.doc_header_color = ""

    def _compute_bookmarks(self) -> None:
        self.bm_full: Dict[str, int] = {}
        self.bm_stripped: Dict[str, int] = {}
        self.bm_titles: Dict[str, str] = {}
        for lvl, title in self.doc.outline:
            k = norm_key(title)
            if not k:
                continue
            self.bm_full.setdefault(k, lvl)
            self.bm_titles.setdefault(k, title)
            p = parse_numbering(clean_text(title))
            if p:
                self.bm_stripped.setdefault(norm_key(p[2]), lvl)

    def _bookmark_level(self, text: str) -> Optional[int]:
        k = norm_key(text)
        if k in self.bm_full:
            return self.bm_full[k]
        p = parse_numbering(text)
        if p:
            k2 = norm_key(p[2])
            if k2 in self.bm_full:
                return self.bm_full[k2]
            if k2 in self.bm_stripped:
                return self.bm_stripped[k2]
        if k in self.bm_stripped:
            return self.bm_stripped[k]
        return None

    # -------------------------------------------------------------- merging
    def _same_style(self, a: TextLine, b: TextLine) -> bool:
        """Two lines can be merged only if they share a font size — bold,
        italic and colour are all acceptable header styles and don't affect
        the merge decision."""
        return abs(a.font_size - b.font_size) <= 0.4

    def _can_merge(self, cur: TextLine, nxt: TextLine) -> bool:
        if cur.page_number != nxt.page_number or nxt.is_noise:
            return False
        gap = nxt.y_top - cur.y_bottom
        if gap > 0.9 * cur.font_size or gap < -0.5 * cur.font_size:
            return False
        if self.bm_full and norm_key(cur.text + nxt.text) in self.bm_full:
            return True
        if NUM_ONLY_RE.match(cur.text) and len(cur.text) <= 8:
            return nxt.x0 >= cur.x0 - 2 and abs(nxt.y_top - cur.y_top) < cur.font_size * 2
        if not self._same_style(cur, nxt):
            return False
        if cur.text.endswith(SENTENCE_END) or BULLET_RE.match(cur.text) or BULLET_RE.match(nxt.text):
            return False
        if parse_numbering(nxt.text) or nxt.text.lower() in STANDARD_HEADINGS:
            return False
        r = cur.font_size / self.body
        near_top = cur.y_top <= TOP_OF_PAGE_RATIO * cur.page_height
        if not (r >= MIN_FONT_RATIO_FOR_HEADER or near_top or cur.gap_above is None):
            return False
        if cur.in_table != nxt.in_table:
            return False
        same_left = abs(cur.x0 - nxt.x0) <= 0.35 * cur.font_size * 3
        cc, nc = (cur.x0 + cur.x1) / 2, (nxt.x0 + nxt.x1) / 2
        if not (same_left or abs(cc - nc) <= 0.04 * cur.page_width):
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
            cur = lines[i]
            cur = TextLine(**{**cur.__dict__, "span": (cur.idx, cur.idx)})
            while i + 1 < len(lines) and self._can_merge(cur, lines[i + 1]):
                nxt = lines[i + 1]
                cur = TextLine(
                    text=clean_text(cur.text + " " + nxt.text),
                    font_size=max(cur.font_size, nxt.font_size),
                    is_bold=cur.is_bold and nxt.is_bold,
                    is_italic=cur.is_italic and nxt.is_italic,
                    color=cur.color or nxt.color,
                    page_number=cur.page_number,
                    y_top=cur.y_top, y_bottom=nxt.y_bottom,
                    x0=min(cur.x0, nxt.x0), x1=max(cur.x1, nxt.x1),
                    page_width=cur.page_width, page_height=cur.page_height,
                    font_name=cur.font_name, is_mono=cur.is_mono, in_table=cur.in_table,
                    gap_above=cur.gap_above, gap_below=nxt.gap_below,
                    idx=cur.idx, span=(cur.span[0], nxt.idx))
                i += 1
            out.append(cur)
            i += 1
        return out

    # -------------------------------------------------------------- scoring
    def _make_candidate(self, ln: TextLine) -> HeaderCandidate:
        score, features, hard_reject, depth = self._score(ln)
        c = HeaderCandidate(ln, features, score, hard_reject, depth)
        if "bookmark" in features:
            c.bookmark_level = self._bookmark_level(ln.text)
            c.hard_reject = False
            if c.score < self.threshold:                  # bookmarks override score
                c.score, c.source = self.threshold, "bookmark"
        return c

    def _score(self, ln: TextLine) -> Tuple[float, Dict[str, float], bool, int]:
        """Compute the total score for a line.

        Returns (score, features, hard_reject, number_depth).
        Hard-reject means "definitely not a header" — no signal in the world
        can rescue it.
        """
        f: Dict[str, float] = {}
        hard = False

        t = ln.text
        num = parse_numbering(t)
        depth = num[1] if num else 0
        rest = num[2] if num else t
        letters = [c for c in t if c.isalpha()]

        # --- hard rejects
        if len(t) < HEADER_MIN_CHARS:
            return -10.0, {"too_short": -10.0}, True, 0
        if not letters and not NUM_ONLY_RE.match(t):
            return -10.0, {"no_letters": -10.0}, True, 0

        # --- weighted signals
        f.update(self._score_font_size(ln))
        f.update(self._score_text_style(t, rest, letters))
        f.update(self._score_numbering(ln, t, num, rest))
        f.update(self._score_length(t))
        hard = self._score_punctuation(ln, t, num, letters, f) or hard
        hard = self._score_rejects(ln, t, f) or hard
        f.update(self._score_geometry(ln))
        f.update(self._score_position(ln))
        f.update(self._score_color(ln))
        f.update(self._score_bookmark(t))
        f.update(self._score_slide_title(ln))

        return sum(f.values()), f, hard, depth

    # ------- individual signal groups --------------------------------------
    def _score_font_size(self, ln: TextLine) -> Dict[str, float]:
        f: Dict[str, float] = {}
        r = ln.font_size / self.body if self.body else 1.0
        f["size"] = (3.5 if r >= 1.5 else 3.0 if r >= 1.25 else 2.0 if r >= 1.1
                     else 0.8 if r >= 1.04 else -1.5 if r < 0.9 else 0.0)
        max_size = self.page_max_size.get(ln.page_number, 0.0)
        if max_size > 0 and ln.font_size >= max_size - 0.05:
            f["max_size_on_page"] = 3.5
        return f

    def _score_text_style(self, t: str, rest: str, letters: List[str]) -> Dict[str, float]:
        """Caps / title-case. Bold and italic are intentionally NOT scored —
        all three (bold, italic, normal) are acceptable header styles."""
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
            f["numbering"] = 1.0                          # detached number fragment
        if norm_key(rest).strip() and rest.strip(" :.").lower() in STANDARD_HEADINGS:
            f["standard_heading"] = 2.5
        return f

    def _score_length(self, t: str) -> Dict[str, float]:
        n, nw = len(t), len(t.split())
        if nw > HEADER_MAX_WORDS:
            return {"length": -2.0}
        v = 0.7 if n <= 60 else 0.3 if n <= 100 else -1.5 if n <= 160 else -4.0
        return {"length": v}

    def _score_punctuation(self, ln: TextLine, t: str,
                            num: Optional[Tuple[str, int, str]],
                            letters: List[str], f: Dict[str, float]) -> bool:
        hard = False
        if t.endswith(SENTENCE_END) and not (num and len(t) < 5):
            f["ends_sentence"] = -2.0
        elif t.endswith(":"):
            f["ends_colon"] = -0.5
        if letters and t[0].isalpha() and t[0].islower():
            f["lower_start"] = -2.5
            hard = True
        return hard

    def _score_rejects(self, ln: TextLine, t: str, f: Dict[str, float]) -> bool:
        hard = False
        r = ln.font_size / self.body if self.body else 1.0
        if BULLET_RE.match(t) and not parse_numbering(t):
            f["bullet"] = -3.0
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
        n = len(t)
        sym = sum(1 for c in t if not c.isalnum() and not c.isspace()) / max(n, 1)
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
        if abs(centre - ln.page_width / 2) < 0.03 * ln.page_width and (ln.x1 - ln.x0) < 0.8 * self.text_width:
            f["centered"] = 0.5
        return f

    def _score_position(self, ln: TextLine) -> Dict[str, float]:
        f: Dict[str, float] = {}
        if ln.gap_above is None:
            f["first_on_page"] = 1.8
        else:
            ratio = ln.gap_above / self.median_gap
            f["space_before"] = 1.0 if ratio >= 2.0 else 0.5 if ratio >= 1.4 else 0.0
        if ln.y_top <= TOP_OF_PAGE_RATIO * ln.page_height:
            f["near_top_of_page"] = 0.8
        if ln.gap_below is not None and ln.gap_below / self.median_gap >= 1.4:
            f["space_after"] = 0.5
        return f

    def _score_color(self, ln: TextLine) -> Dict[str, float]:
        """A line in the document-wide header colour is rewarded.

        Bold / italic / normal are all acceptable — colour is the only
        per-document style signal we still use, and only as a positive match.
        """
        if self.doc_header_color and ln.color == self.doc_header_color:
            return {"header_color_match": 1.5}
        return {}

    def _score_bookmark(self, t: str) -> Dict[str, float]:
        if self.bm_full and self._bookmark_level(t) is not None:
            return {"bookmark": 4.0}
        return {}

    def _score_slide_title(self, ln: TextLine) -> Dict[str, float]:
        if self.doc.is_deck and self.page_title.get(ln.page_number) == ln.span[0]:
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
        best: Dict[int, Tuple[float, float, int]] = {}
        for l in lines:
            if l.y_top > 0.35 * l.page_height or BULLET_RE.match(l.text) or CAPTION_RE.match(l.text):
                continue
            if not any(c.isalpha() for c in l.text) or l.is_mono:
                continue
            if not (l.font_size / self.body >= 1.05):
                continue
            key = (round(l.font_size, 1), -l.y_top)
            if l.page_number not in best or key > best[l.page_number][:2]:
                best[l.page_number] = (key[0], key[1], l.span[0])
        return {p: v[2] for p, v in best.items()}

    def _slide_safety_net(self, cands: List[HeaderCandidate],
                          accepted: List[HeaderCandidate]) -> List[HeaderCandidate]:
        have = {c.line.page_number for c in accepted}
        out: List[HeaderCandidate] = []
        for c in cands:
            p = c.line.page_number
            if p in have or self.page_title.get(p) != c.line.span[0]:
                continue
            if c.score >= self.threshold - 2.5 and not c.hard_reject or "slide_title" in c.features:
                if c.hard_reject and "toc_leader" in c.features:
                    continue
                c.source = "slide-title"
                out.append(c)
                have.add(p)
        return out

    # ------------------------------------------------------ style propagation
    def _style(self, ln: TextLine) -> Tuple[float]:
        """A line's 'style' for propagation = its font size only. Bold,
        italic and colour are all acceptable header styles and don't affect
        propagation."""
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
        # Cluster font sizes (tolerance 0.6 pt). Bold / italic / colour do
        # NOT affect the level ranking.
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
            lvl = c.bookmark_level or (c.number_depth or None)
            if lvl:
                votes[style(c)].append(lvl)

        voted = {st: round(statistics.median(v)) for st, v in votes.items()}
        has_numbered = bool(voted)

        def relative_level(st: int) -> int:
            if not voted:
                return rank[st]
            larger = [voted[v] for v in voted if v < st]
            if not larger:
                return min(voted.values()) - 1
            nearest = max(v for v in voted if voted[v] in larger and v < st)
            return voted[nearest] + 1

        raw: List[int] = []
        for c in accepted:
            st = style(c)
            std = (norm_key(c.line.text) in {norm_key(h) for h in STANDARD_HEADINGS}
                   and not c.number_depth)
            if c.bookmark_level:
                lvl = c.bookmark_level
            elif c.number_depth:
                lvl = c.number_depth
            elif st in voted:
                lvl = voted[st]
            elif std and has_numbered:
                lvl = min(voted.values())
            else:
                lvl = relative_level(st)
            raw.append(min(max(lvl, 0), 6))

        # Compress to consecutive levels 1..n, preserving order.
        mapping = {v: i + 1 for i, v in enumerate(sorted(set(raw)))}
        return [mapping[v] for v in raw]

    def _report_unmatched_bookmarks(self, accepted: List[HeaderCandidate]) -> None:
        got = {norm_key(c.line.text) for c in accepted}
        got |= {norm_key(parse_numbering(c.line.text)[2])
                for c in accepted if parse_numbering(c.line.text)}
        self.unmatched_bookmarks = [t for k, t in self.bm_titles.items() if k not in got]


# ============================================================================
# 4. Pipeline
# ============================================================================


class PDFSectionizer:
    def __init__(self, detector: Optional["HeuristicHeaderDetector"] = None,
                 skip_tables: bool = True,
                 deck_mode: Optional[bool] = None) -> None:
        self.detector = detector or HeuristicHeaderDetector()
        self.skip_tables = skip_tables
        self.deck_mode = deck_mode
        self.doc = DocInfo()
        self.flat: List[Section] = []

    def process(self, pdf_path: str) -> List[Section]:
        lines, self.doc = self._extract_lines(pdf_path)
        if not lines:
            return []
        self._mark_noise(lines)
        candidates = self.detector.detect(lines, self.doc)
        self.flat = self._build_sections(candidates, lines)
        return self._nest(self.flat)

    # ------------------------------------------------------------ extraction
    def _extract_lines(self, pdf_path: str) -> Tuple[List[TextLine], DocInfo]:
        all_lines: List[TextLine] = []
        doc = DocInfo()
        with pdfplumber.open(pdf_path) as pdf:
            doc.n_pages = len(pdf.pages)
            doc.outline = self._read_outline(pdf)
            widths: List[float] = []
            heights: List[float] = []
            chars: List[int] = []
            for pno, page in enumerate(pdf.pages, start=1):
                page_lines = self._page_lines(page, pno)
                all_lines.extend(page_lines)
                widths.append(float(page.width))
                heights.append(float(page.height))
                chars.append(sum(len(l.text) for l in page_lines))
        for i, l in enumerate(all_lines):
            l.idx = i
        if self.deck_mode is None and widths:
            landscape = statistics.median(widths) > 1.15 * statistics.median(heights)
            doc.is_deck = landscape and statistics.median(chars) < 1800
        else:
            doc.is_deck = bool(self.deck_mode)
        return all_lines, doc

    @staticmethod
    def _read_outline(pdf) -> List[Tuple[int, str]]:
        out: List[Tuple[int, str]] = []
        try:
            for lvl, title, *_ in pdf.doc.get_outlines():
                if isinstance(title, bytes):
                    title = title.decode("utf-16" if title[:2] in (b"\xfe\xff", b"\xff\xfe") else "latin-1",
                                         errors="ignore")
                title = clean_text(str(title or ""))
                if title:
                    out.append((int(lvl), title))
        except Exception:
            pass
        return out

    def _page_lines(self, page, pno: int) -> List[TextLine]:
        W, H = float(page.width), float(page.height)
        words = page.extract_words(
            extra_attrs=["fontname", "size", "upright", "non_stroking_color"],
            keep_blank_chars=False, use_text_flow=False,
            x_tolerance=2, y_tolerance=2)
        words = [w for w in words if w.get("upright", 1) and w["text"].strip()]
        if not words:
            return []
        tables = []
        if self.skip_tables:
            try:
                for t in page.find_tables():
                    if len(t.rows) >= 2 and max(len(r.cells) for r in t.rows) >= 2:
                        tables.append(t.bbox)
            except Exception:
                pass

        # Cluster words into rows by vertical centre.
        words.sort(key=lambda w: (w["top"], w["x0"]))
        rows: List[dict] = []
        for w in words:
            mid, h = (w["top"] + w["bottom"]) / 2, w["bottom"] - w["top"]
            if rows and abs(mid - rows[-1]["mid"]) <= 0.45 * max(h, rows[-1]["h"]):
                r = rows[-1]
                r["words"].append(w)
                r["mid"] = (r["mid"] * (len(r["words"]) - 1) + mid) / len(r["words"])
                r["h"] = max(r["h"], h)
            else:
                rows.append({"words": [w], "mid": mid, "h": h})

        # Two-column handling.
        gutter = self._find_gutter(words, W)
        segments: List[Tuple[str, List[dict]]] = []
        for r in rows:
            ws = sorted(r["words"], key=lambda w: w["x0"])
            if gutter is None:
                segments.append(("S", ws))
                continue
            left = [w for w in ws if w["x1"] <= gutter + 1]
            right = [w for w in ws if w["x0"] >= gutter - 1]
            if left and right and len(left) + len(right) == len(ws):
                segments.append(("L", left))
                segments.append(("R", right))
            elif left + right and len(left) + len(right) == len(ws):
                segments.append(("L" if left else "R", left or right))
            else:
                segments.append(("S", ws))                # full-width row
        if gutter is not None:
            ordered: List[Tuple[str, List[dict]]] = []
            lbuf: List[Tuple[str, List[dict]]] = []
            rbuf: List[Tuple[str, List[dict]]] = []
            for side, ws in segments:
                if side == "S":
                    ordered += lbuf + rbuf + [(side, ws)]
                    lbuf, rbuf = [], []
                elif side == "L":
                    lbuf.append((side, ws))
                else:
                    rbuf.append((side, ws))
            ordered += lbuf + rbuf
            segments = ordered

        return [self._make_line(ws, pno, W, H, tables) for _, ws in segments]

    @staticmethod
    def _find_gutter(words: List[dict], page_w: float) -> Optional[float]:
        n = len(words)
        if n < 60:
            return None
        lo, hi, step = page_w * 0.3, page_w * 0.7, 2.0
        tol = max(1, int(0.015 * n))
        xs = [lo + i * step for i in range(int((hi - lo) / step) + 1)]
        free = [sum(1 for w in words if w["x0"] < x < w["x1"]) <= tol for x in xs]
        best, cur, start = (0, 0), 0, 0
        for i, ok in enumerate(free + [False]):
            if ok:
                if cur == 0:
                    start = i
                cur += 1
            else:
                if cur > best[0]:
                    best = (cur, start)
                cur = 0
        run, s = best
        if run * step < 10:
            return None
        g = xs[s] + run * step / 2
        left = sum(1 for w in words if w["x1"] <= g)
        right = sum(1 for w in words if w["x0"] >= g)
        return g if min(left, right) >= 0.2 * n else None

    @staticmethod
    def _make_line(ws: List[dict], pno: int, W: float, H: float,
                   tables: List[Tuple[float, float, float, float]]) -> TextLine:
        text = clean_text(" ".join(w["text"] for w in ws))
        size_w: Counter = Counter()
        bold_chars = mono_chars = italic_chars = 0
        color_w: Counter = Counter()
        total = 0
        for w in ws:
            n = max(len(w["text"]), 1)
            size_w[round(w["size"], 1)] += n
            fn = strip_subset(w["fontname"])
            total += n
            bold_chars += n if font_is_bold(fn) else 0
            italic_chars += n if font_is_italic(fn) else 0
            mono_chars += n if font_is_mono(fn) else 0
            col = normalize_color(w.get("non_stroking_color"))
            if col:
                color_w[col] += n
        in_tab = sum(1 for w in ws
                     if any(b[0] <= (w["x0"] + w["x1"]) / 2 <= b[2]
                            and b[1] <= (w["top"] + w["bottom"]) / 2 <= b[3]
                            for b in tables))
        return TextLine(
            text=text,
            font_size=size_w.most_common(1)[0][0],
            is_bold=bold_chars / total >= 0.6,
            is_italic=italic_chars / total >= 0.6,
            color=color_w.most_common(1)[0][0] if color_w else "",
            page_number=pno,
            y_top=min(w["top"] for w in ws),
            y_bottom=max(w["bottom"] for w in ws),
            x0=min(w["x0"] for w in ws),
            x1=max(w["x1"] for w in ws),
            page_width=W, page_height=H,
            font_name=strip_subset(ws[0]["fontname"]),
            is_mono=mono_chars / total >= 0.6,
            in_table=in_tab / len(ws) >= 0.6)

    # -------------------------------------------------------------- noise
    def _mark_noise(self, lines: List[TextLine]) -> None:
        n_pages = self.doc.n_pages
        sig = lambda l: re.sub(r"\d+", "#", clean_text(l.text).lower())  # noqa: E731
        pages_by_sig: Dict[str, set] = defaultdict(set)
        for l in lines:
            pages_by_sig[sig(l)].add(l.page_number)
        for l in lines:
            in_band = l.y_top < 0.09 * l.page_height or l.y_bottom > 0.91 * l.page_height
            if not in_band:
                continue
            if PAGE_NUM_RE.match(l.text.strip()):
                l.is_noise = True
            elif n_pages >= 3 and len(pages_by_sig[sig(l)]) >= max(3, 0.4 * n_pages):
                l.is_noise = True

    # ------------------------------------------------------------ sections
    def _build_sections(self, candidates: List[Tuple[HeaderCandidate, int]],
                        lines: List[TextLine]) -> List[Section]:
        if not candidates:
            text = "\n".join(l.text for l in lines if not l.is_noise)
            return [Section("Document", 1, text, 1, lines[-1].page_number)]
        starts = {c.line.span[0]: (c, lvl) for c, lvl in candidates}
        skip: set = set()
        for c, _ in candidates:
            skip.update(range(c.line.span[0] + 1, c.line.span[1] + 1))

        sections: List[Section] = []
        cur: Optional[Section] = None
        buf: List[str] = []
        pre: List[str] = []
        last_page = 1

        def close() -> None:
            if cur is not None:
                cur.content = "\n".join(buf).strip()
                cur.page_end = last_page

        for l in lines:
            if l.idx in skip:
                last_page = l.page_number
                continue
            if l.idx in starts:
                c, lvl = starts[l.idx]
                title = c.line.text
                key = norm_key(CONT_RE.sub("", title))
                if (self.doc.is_deck and cur is not None
                        and key and key == norm_key(CONT_RE.sub("", cur.title))):
                    last_page = l.page_number
                    continue
                close()
                if cur is None and pre:
                    sections.append(Section("Preamble", 1, "\n".join(pre).strip(), 1, l.page_number))
                cur = Section(title, lvl, "", l.page_number)
                sections.append(cur)
                buf = []
            elif l.is_noise:
                pass
            elif cur is None:
                pre.append(l.text)
            else:
                buf.append(l.text)
            last_page = l.page_number
        close()
        return sections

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


def get_body_font_size(lines: List[TextLine]) -> float:
    w: Counter = Counter()
    for l in lines:
        if l.text.strip():
            w[round(l.font_size * 2) / 2] += len(l.text)
    return w.most_common(1)[0][0] if w else 12.0


def print_tree(sections: List[Section], depth: int = 0) -> None:
    for s in sections:
        print(f"{'  ' * depth}[L{s.level}] {s.title}  (p.{s.page_start}-{s.page_end})")
        print_tree(s.subsections, depth + 1)


def to_dict(s: Section) -> dict:
    return asdict(s)


def main() -> None:
    ap = argparse.ArgumentParser(description="Detect section headers in a PDF")
    ap.add_argument("pdf")
    ap.add_argument("--json", help="write the section tree to this JSON file")
    ap.add_argument("--debug", action="store_true",
                    help="show scores, borderline lines, unmatched bookmarks")
    ap.add_argument("--threshold", type=float, default=3.0,
                    help="lower = more headers (default 3.0)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--deck", action="store_true", help="force slide-deck mode")
    g.add_argument("--no-deck", action="store_true", help="disable slide-deck mode")
    ap.add_argument("--body-size", type=float, default=None, help="override body font size")
    a = ap.parse_args()

    det = HeuristicHeaderDetector(body_font_size=a.body_size, threshold=a.threshold)
    sec = PDFSectionizer(det, deck_mode=True if a.deck else False if a.no_deck else None)
    tree = sec.process(a.pdf)
    print_tree(tree)

    if a.debug:
        print(f"\n# body font ~{det.body}pt | deck mode: {sec.doc.is_deck} | "
              f"bookmarks: {len(sec.doc.outline)} | pages: {sec.doc.n_pages}",
              file=sys.stderr)
        if det.borderline:
            print("# Borderline lines (rejected, close to threshold):", file=sys.stderr)
            for c in det.borderline:
                print(f"   p.{c.line.page_number} score={c.score:.1f} {c.line.text[:80]!r}",
                      file=sys.stderr)
        if det.unmatched_bookmarks:
            print("# Bookmarks with no matching detected header:", file=sys.stderr)
            for t in det.unmatched_bookmarks:
                print(f"   {t!r}", file=sys.stderr)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump([to_dict(s) for s in tree], fh, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
