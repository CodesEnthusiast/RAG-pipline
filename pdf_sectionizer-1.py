"""
pdf_sectionizer.py
==================

Split a PDF document into *sections* (title + body) using the visual cues that
a human reader uses: **font size**, boldness, line isolation and line shape.

Two jobs, exactly as requested:

1. **Noise elimination** — lines/words that are *not* real titles
   ("Chapter 3", "Example 2", "Lecture 5", "Slide 12", ...) are detected and
   removed instead of being mistaken for section titles.

2. **Title / content splitting** — a line becomes a section title when its
   font size is larger than the text that follows it, or when it has the same
   size as the following sentence but is still clearly a standalone
   heading (bold, isolated, short, no sentence punctuation). Titles may carry
   a *subtitle* (a smaller line right underneath) and *sub-headings* inside
   their body.

3. **Wrapped titles** — a title that is broken over two lines ("Introduction
   to Machine" / "Learning") is recognised by its two halves sharing a page,
   a nearly identical large font size and no content in between. The two lines
   are then read as one title.

4. **Single characters** — a line holding nothing but one letter or digit is
   never a title; it is a list marker or an artefact.

5. **Sentence continuations** — a heading starts with a capital letter, a
   digit or an opening quote. A line that starts with a lower case letter
   ("type, attempting to overcome ...") or with a symbol ("& the equilibrium
   quantity = 200") is the rest of a sentence and stays in the body.

6. **Short headings** — a title never runs to more than
   ``Config.max_heading_words`` words (9 by default). A longer line is a
   sentence, not a heading, and stays in the body.

7. **Formulas are not headings** — a line that carries a mathematical symbol
   or sign ("Equilibrium price = 30", "W = X Y", "a < b") is a formula, so it
   is never used as a title.

8. **The font size has to stand out** — a heading is bigger than the rest of
   the lines. The tool measures the range between the font size of a line and
   the font size of the text around it, and a heading has to stand out by at
   least ``Config.min_size_gap`` points to be accepted.

9. **A heading has its own colour** — a heading is often printed in a
   different colour from the running text of its page. A line that has the
   colour *and* the size of the body text of its page is ordinary text and
   is not a heading. A heading either differs in colour from the body text or
   stands out from it by its size.

10. **Title word counter** — every title gets a word count. A preposition
   ("of", "on", "in", ...) or "and" in the *middle* of a title is a joining
   word and is not counted as a word of its own, so "The Impact of Demand
   shifting on the equilibrium market" counts 7 words, not 9. The counts per
   page are available from ``page_title_word_counts``.

Design notes
------------
* The code is written to be read by a human first, executed second.
  Every decision lives in one small, named function with a docstring that
  states the rule it implements.
* All magic numbers are collected in one :class:`Config` object, so behaviour
  can be tuned without touching the logic.
* Extraction is done with `pdfplumber` because it exposes the per-word font
  size and font name, which is exactly what the rules need.
* Glyphs that come from symbol fonts (bullet and arrow characters in the
  private use area) are dropped, so the output is readable text.

Quick start
-----------
    python pdf_sectionizer.py lecture.pdf                     # print sections
    python pdf_sectionizer.py lecture.pdf -f json -o out.json
    python pdf_sectionizer.py lecture.pdf -f md -o out.md
    python pdf_sectionizer.py lecture.pdf --explain           # why each title?

Library use
-----------
    from pdf_sectionizer import sectionize, write_markdown

    sections = sectionize("lecture.pdf")
    write_markdown(sections, "lecture.md")

Dependencies: pip install pdfplumber
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field, asdict
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Sequence

import pdfplumber


# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------

#: Words that mark a line as *structural noise* rather than a real title.
#: Every pattern is anchored at both ends, so only lines that consist of
#: nothing but the marker are matched. A line such as "Chapter 3: Overview"
#: therefore survives with its prefix stripped (see ``NOISE_PREFIXES``).
NOISE_PATTERNS: List[str] = [
    r"^\s*chapters?\s*\d*\s*[:.\-–]*\s*$",         # Chapter / Chapter 3 / Chapter 3:
    r"^\s*examples?\s*\d*\s*[:.\-–]*\s*$",          # Example / Example 2 / Example:-
    r"^\s*lectures?\s*\d*\s*[:.\-–]*\s*$",           # Lecture / Lecture 5
    r"^\s*slides?\s*\d*\s*[:.\-–]*\s*$",             # Slide / Slide 12
    r"^\s*lessons?\s*\d*\s*[:.\-–]*\s*$",
    r"^\s*seminars?\s*\d*\s*[:.\-–]*\s*$",
    r"^\s*tutorials?\s*\d*\s*[:.\-–]*\s*$",
    r"^\s*exercises?\s*\d*\s*[:.\-–]*\s*$",
    r"^\s*problems?\s*\d*\s*[:.\-–]*\s*$",
    r"^\s*homework\s*\d*\s*[:.\-–]*\s*$",
    r"^\s*assignments?\s*\d*\s*[:.\-–]*\s*$",
    r"^\s*parts?\s*\d*\s*[:.\-–]*\s*$",
    r"^\s*units?\s*\d*\s*[:.\-–]*\s*$",
    r"^\s*appendi(x|ces)\s*[\w]*\s*[:.\-–]*\s*$",
    r"^\s*pages?\s*\d*\s*[:.\-–]*\s*$",
    r"^\s*weeks?\s*\d*\s*[:.\-–]*\s*$",
    r"^\s*sessions?\s*\d*\s*[:.\-–]*\s*$",
    r"^\s*sections?\s*\d+\s*[:.\-–]*\s*$",
    r"^\s*figures?\s*\d+\s*[:.\-–]*\s*$",
    r"^\s*tables?\s*\d+\s*[:.\-–]*\s*$",
    r"^\s*vol(ume)?\.?\s*\d+\s*[:.\-–]*\s*$",
    r"^\s*(prof|dr)\.?\s+[A-Z][\w\.]*\s*$",          # Prof. Smith
    r"^\s*page\s*\d+\s*(of|/)\s*\d+\s*$",
]

#: Characters that mark the end of a sentence. A title normally does *not*
#: end with one of them, which is a strong "this is a heading" signal.
SENTENCE_ENDINGS = ".!?;"

#: Prepositions and "and". Inside a title these are joining words: they are
#: not counted as words of their own (see :func:`title_word_count`).
CONNECTOR_WORDS = frozenset({
    "and",
    "of", "on", "in", "at", "to", "for", "from", "with", "by", "about", "as",
    "into", "onto", "over", "under", "between", "among", "through", "during",
    "before", "after", "against", "within", "without", "across", "toward",
    "towards", "upon", "per", "via", "vs", "versus", "around", "behind",
    "beyond", "near", "off", "out", "past", "since", "until", "up", "down",
})


def _bare_word(token: str) -> str:
    """A token without surrounding punctuation, in lower case."""
    return token.strip(" \t.,;:!?\"'()[]{}\u201c\u201d\u2018\u2019").lower()


def title_word_count(title: str, merge_connectors: bool = True) -> int:
    """Count the words of a title.

    A preposition or "and" that stands in the *middle* of the title is a
    joining word, so it does not count as a word of its own::

        "The Impact of Demand shifting on the equilibrium market"

    has 9 tokens, but "of" and "on" are joiners, so the title counts 7 words.

    The first and the last word are always counted, even when they are
    prepositions ("On Liberty", "What Demand Depends On").
    """
    tokens = title.split()
    if not merge_connectors:
        return len(tokens)

    count = 0
    last = len(tokens) - 1
    for position, token in enumerate(tokens):
        in_the_middle = 0 < position < last
        if in_the_middle and _bare_word(token) in CONNECTOR_WORDS:
            continue
        count += 1
    return count


#: Font-name fragments that mark a font as bold. Real world PDFs use a
#: wide variety of names ("Helvetica-Bold", "Arial-BoldMT", "Calibri-Bold",
#: "Font:Bold", ...), so several spellings are accepted.
BOLD_FONT_HINTS = ("bold", "black", "heavy", "semibold", "demibold", "-bd")

#: Font-name fragments that mark a font as italic.
ITALIC_FONT_HINTS = ("italic", "oblique")


def _font_is_bold(fontname: str) -> bool:
    """True when a font name looks like a bold face."""
    name = (fontname or "").lower()
    return any(hint in name for hint in BOLD_FONT_HINTS)


def _font_is_italic(fontname: str) -> bool:
    """True when a font name looks like an italic or oblique face."""
    name = (fontname or "").lower()
    return any(hint in name for hint in ITALIC_FONT_HINTS)

#: Prefix fragments stripped from a line before it is tested for noise.
NOISE_PREFIXES: List[str] = [
    r"^\s*chapter\s*\d+\s*[:.\-–]?\s*",
    r"^\s*chapters?\s*[:.\-–]\s*",
    r"^\s*example\s*\d+\s*[:.\-–]?\s*",
    r"^\s*examples?\s*[:.\-–]\s*",
    r"^\s*lecture\s*\*\d+\s*[:.\-–]?\s*",
    r"^\s*lectures?\s*[:.\-–]\s*",
    r"^\s*slide\s*\d+\s*[:.\-–]?\s*",
    r"^\s*lesson\s*\d+\s*[:.\-–]?\s*",
    r"^\s*part\s*\d+\s*[:.\-–]?\s*",
    r"^\s*unit\s*\d+\s*[:.\-–]?\s*",
]


@dataclass
class Config:
    """Every tunable knob of the sectionizer.

    Attributes
    ----------
    drop_noise_lines:
        When True (default) a noise line is removed completely from the
        output. When False it is kept in the body text but is still never
        allowed to become a title.
    strip_noise_prefix:
        Remove the "Chapter 3:" style prefix from a title that survives.
    body_size:
        Font size of ordinary body text. ``None`` means "estimate it".
    size_ratio:
        A line is a title when its size >= body_size * size_ratio.
    large_size_ratio:
        A line is definitely a title when its size >= body_size * this.
    max_heading_words:
        A title longer than this many words is treated as a sentence and is
        never used as a title.
    max_heading_chars:
        A title longer than this many characters is treated as a sentence.
    sentence_endings:
        Characters that mark the end of a sentence (used to reject sentences
        that merely look short).
    size_tolerance:
        Two font sizes count as "equal" when they differ by less than this.
    gap_factor:
        A line is "isolated" when the vertical gap above it is this many
        times larger than the median gap of the document.
    attach_subtitles:
        Attach the smaller line right below a title to that title.
    subtitle_min_ratio:
        Minimum subtitle size relative to the body size.
    subtitle_max_ratio:
        Maximum subtitle size relative to its title size.
    min_heading_score:
        Threshold of the heading score (see :func:`score_heading`).
    paragraph_gap_factor:
        A new paragraph starts when the vertical gap between two lines is
        this many times larger than the normal line spacing.
    preamble_title:
        Title given to the text that appears before the first title (a cover
        page or an abstract). Set it to an empty string to drop that text.
    allow_single_char_title:
        When False (default) a line that consists of a single character (for
        example a stray "A" or a stray "7") is never treated as a title.
    merge_wrapped_titles:
        When True (default) two titles on the same page that use nearly the
        same, large font size and have no content between them are treated as
        one title that is wrapped over two lines.
    merge_min_ratio:
        A title is "large" - and therefore a candidate for merging - when its
        font size is at least ``body_size * merge_min_ratio``.
    merge_size_tolerance:
        Two font sizes count as "nearly the same" when they differ by less
        than this many points.
    require_heading_start:
        When True (default) a heading must start with a capital letter, a
        digit or an opening quote. A line that starts with a lower case
        letter or a symbol is treated as the continuation of a sentence.
    allow_math_headers:
        When False (default) a line that contains a mathematical symbol or
        sign ("x = 5", "a < b", "W = X Y") is never treated as a title.
    min_size_gap:
        How many points a heading must stand out from the surrounding text.
        This is the "range" between the font size of the heading and the
        font size of the rest of the lines.
    use_color_signal:
        When True (default) a heading that is printed in the colour *and* the
        size of the body text of its page is treated as ordinary text and is
        not a heading. A heading that differs in colour, or that stands out
        by its size, is kept.
    merge_connector_words:
        When True (default) a preposition or "and" in the middle of a title
        is not counted as a word of its own. This title word count is used by
        the ``max_heading_words`` rule and is reported for every section.
    skip_pages_without_title:
        When True (default) a page on which no line stands out from the rest
        of the page by at least ``min_size_gap`` points has no title at all,
        and the page is skipped. The largest word or sentence of such a page
        is not promoted to a title merely because it is the largest one: it
        has the same size as the other text, and nothing else marks it as a
        heading. Use ``--keep-flat-pages`` to switch the rule off.
    largest_title_per_page:
        When True (default) the title of a page is the line (or the wrapped
        lines) with the **highest font size** among the title candidates of
        that page. Smaller candidates of the same page (card labels, step
        numbers, list markers, sub headings) are not page titles and become
        ordinary content again. Use ``--keep-small-titles`` to switch it off.
    """

    drop_noise_lines: bool = True
    strip_noise_prefix: bool = True
    body_size: Optional[float] = None
    size_ratio: float = 1.10
    large_size_ratio: float = 1.22
    max_heading_words: int = 9
    max_heading_chars: int = 120
    sentence_endings: str = SENTENCE_ENDINGS
    size_tolerance: float = 0.35
    gap_factor: float = 1.8
    attach_subtitles: bool = True
    subtitle_min_ratio: float = 1.02
    subtitle_max_ratio: float = 0.97
    min_heading_score: float = 3.0
    paragraph_gap_factor: float = 1.8
    preamble_title: str = "(preamble)"
    allow_single_char_title: bool = False
    merge_wrapped_titles: bool = True
    merge_min_ratio: float = 1.22
    merge_size_tolerance: float = 1.0
    require_heading_start: bool = True
    allow_math_headers: bool = False
    min_size_gap: float = 1.5
    use_color_signal: bool = True
    extra_noise_patterns: List[str] = field(default_factory=list)
    merge_connector_words: bool = True
    skip_pages_without_title: bool = True
    largest_title_per_page: bool = True


# ---------------------------------------------------------------------------
# 2. Data model
# ---------------------------------------------------------------------------

@dataclass
class Line:
    """One visual line of text with its typographic properties."""

    page: int
    index: int                       # position inside the whole document
    text: str
    size: float                      # dominant (most common) font size
    max_size: float                  # largest font size on the line
    min_size: float                  # smallest font size on the line
    bold: bool
    italic: bool
    x0: float                        # left edge
    top: float                       # vertical position
    color: str = ""                  # normalised text colour of the line
    gap_above: float = 0.0           # vertical distance to the previous line
    gap_below: float = 0.0           # vertical distance to the next line
    words: List[str] = field(default_factory=list)
    sizes: List[float] = field(default_factory=list)

    @property
    def word_count(self) -> int:
        return len(self.words) if self.words else len(self.text.split())

    def ends_sentence(self, endings: str = SENTENCE_ENDINGS) -> bool:
        """True when the line ends like a finished sentence.

        Titles usually do *not* end with a full stop, which is one of the
        strongest signals that a line is a heading rather than content.
        """
        stripped = self.text.strip()
        return bool(stripped) and stripped[-1] in endings

    @property
    def is_upper_case(self) -> bool:
        letters = [c for c in self.text if c.isalpha()]
        if len(letters) < 4:
            return False
        return all(c.isupper() for c in letters)


@dataclass
class PageStyle:
    """The colours that are used on one page.

    ``body_color`` is the colour of the running text (the colour that carries
    the most characters) and ``distinct`` counts how many different colours
    the page uses at all. When a page uses a single colour there is no colour
    information to be had, and the colour rule stays out of the way.
    """

    body_color: str = ""
    distinct: int = 0


def _normalize_color(value) -> str:
    """Turn a PDF colour into a comparable key.

    PDF colours arrive as a tuple: one number for grey, three for RGB and
    four for CMYK. A grey value is expanded to RGB so that black written as
    grey and black written as RGB end up with the same key.
    """
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        numbers = [round(float(v), 3) for v in value]
        if len(numbers) == 1:
            numbers = numbers * 3          # grey -> RGB
        return ",".join(f"{n:g}" for n in numbers)
    return str(value)


def page_styles(lines: Sequence[Line]) -> dict:
    """Collect the colour information of every page.

    Returns a dict mapping the page number to its :class:`PageStyle`.
    """
    counter: dict = {}
    for line in lines:
        if not line.color:
            continue
        page = counter.setdefault(line.page, {})
        page[line.color] = page.get(line.color, 0) + len(line.text)

    styles: dict = {}
    for page, colours in counter.items():
        body = max(colours.items(), key=lambda kv: kv[1])[0]
        styles[page] = PageStyle(body_color=body, distinct=len(colours))
    return styles


@dataclass
class Section:
    """A titled chunk of the document."""

    title: str
    subtitle: str = ""
    level: int = 1
    page: int = 1
    body: str = ""
    paragraphs: List[str] = field(default_factory=list)
    title_word_count: int = 0        # words in the title (connectors merged)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["word_count"] = len(self.body.split())
        return data


def page_title_word_counts(sections: Sequence["Section"]) -> dict:
    """Word count of the titles on every page.

    Returns a dict ``{page: [(title, words), ...]}``. Prepositions and "and"
    in the middle of a title are not counted as words (see
    :func:`title_word_count`). The preamble is not a title and is skipped.
    """
    pages: dict = {}
    for section in sections:
        if section.level == 0:
            continue
        pages.setdefault(section.page, []).append(
            (section.title, section.title_word_count)
        )
    return pages


# ---------------------------------------------------------------------------
# 3. Noise helpers  (task 1: "Chapter 3", "Example 2", "Lecture 5", ...)
# ---------------------------------------------------------------------------

def _strip_symbol_artifacts(text: str) -> str:
    """Remove characters that come from symbol fonts.

    Bullet and arrow glyphs are stored in the private use area (U+E000 to
    U+F8FF). They carry no readable text and they crash a plain Windows
    console, so they are dropped.
    """
    return "".join(
        ch for ch in text if not (0xE000 <= ord(ch) <= 0xF8FF)
    )


def _normalise(text: str) -> str:
    """Clean up a line of text so it can be compared and printed safely."""
    cleaned = _strip_symbol_artifacts(text or "")
    return re.sub(r"\s+", " ", cleaned).strip()


@lru_cache(maxsize=32)
def _compiled_patterns(patterns: tuple) -> tuple:
    """Compile and cache regexes (compilation is not free, the rules are fixed)."""
    return (
        tuple(re.compile(p, re.IGNORECASE) for p in patterns),
        tuple(re.compile(p, re.IGNORECASE) for p in NOISE_PREFIXES),
    )


def is_noise_line(text: str, config: Config) -> bool:
    """True when the whole line consists of nothing but structural noise.

    ``"Chapter 3"``, ``"Example 2"``, ``"Lecture 5"`` and ``"Slide 12"`` are
    noise; ``"Chapter 3: Overview"`` is *not*, because the meaningful part
    after the marker is kept (see :func:`strip_noise_prefix`).
    """
    candidate = _normalise(text)
    if not candidate:
        return False
    patterns = tuple(NOISE_PATTERNS) + tuple(config.extra_noise_patterns)
    compiled, _ = _compiled_patterns(patterns)
    return any(rx.match(candidate) for rx in compiled)


def strip_noise_prefix(text: str, config: Config) -> str:
    """Remove a leading 'Chapter 3:' style marker from a line.

    ``"Chapter 3: Overview"`` becomes ``"Overview"``. When nothing is left
    the result is an empty string. If the marker was the *only* content of
    the line (``"Example:-"``) the original text is kept, because a title
    made of punctuation is meaningless.
    """
    candidate = _normalise(text)
    _, prefixes = _compiled_patterns(tuple(NOISE_PATTERNS))
    for rx in prefixes:
        candidate = rx.sub("", candidate)
    candidate = candidate.strip()
    # Nothing readable is left -> keep the original line.
    if candidate and not any(ch.isalnum() for ch in candidate):
        return _normalise(text)
    return candidate


def contains_noise_word(text: str) -> bool:
    """True when a line merely *contains* a noise word such as 'Lecture'.

    Such a line is not noise by itself - it may still be a perfectly valid
    title - but the helper is useful for reporting and for stricter modes.
    """
    candidate = _normalise(text).lower()
    keys = ("chapter", "example", "lecture", "slide", "lesson",
            "seminar", "tutorial", "exercise", "homework")
    return any(re.search(rf"\b{k}\b", candidate) for k in keys)


# ---------------------------------------------------------------------------
# 4. Extraction  (text + font metrics, grouped into lines)
# ---------------------------------------------------------------------------

def _cluster_into_lines(words: Sequence[dict], tolerance: float = 2.0) -> List[List[dict]]:
    """Group words into visual lines.

    Words that belong to the same line share (almost) the same ``top``
    coordinate. We walk the words in reading order and start a new line when
    the vertical jump is larger than ``tolerance`` points.
    """
    lines: List[List[dict]] = []
    current: List[dict] = []
    for word in sorted(words, key=lambda w: (round(w["top"], 1), w["x0"])):
        if current:
            reference = current[-1]["top"]
            if abs(word["top"] - reference) > tolerance:
                lines.append(current)
                current = []
        current.append(word)
    if current:
        lines.append(current)
    return lines


def _dominant_size(values: Sequence[float]) -> float:
    """Most frequent font size of a line (ties -> the larger size)."""
    counts: dict = {}
    for value in values:
        key = round(value, 1)
        counts[key] = counts.get(key, 0) + 1
    return max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]


def extract_lines(pdf_path: str | Path) -> List[Line]:
    """Read the PDF and return every non-empty line with its font properties."""
    lines: List[Line] = []
    index = 0

    with pdfplumber.open(str(pdf_path)) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):
            words = page.extract_words(
                extra_attrs=["size", "fontname", "non_stroking_color"],
                keep_blank_chars=False,
                use_text_flow=False,
            )
            if not words:
                continue

            for group in _cluster_into_lines(words):
                text = _normalise(" ".join(w["text"] for w in group))
                if not text:
                    continue

                sizes = [float(w.get("size") or 0.0) for w in group]
                sizes = [s for s in sizes if s > 0] or [10.0]
                fonts = [(w.get("fontname") or "").lower() for w in group]
                bold_chars = sum(
                    len(w["text"]) for w, f in zip(group, fonts) if _font_is_bold(f)
                )
                italic_chars = sum(
                    len(w["text"])
                    for w, f in zip(group, fonts)
                    if _font_is_italic(f)
                )
                total_chars = max(1, sum(len(w["text"]) for w in group))

                # The colour of the line is the colour of most of its words.
                colour_chars: dict = {}
                for word in group:
                    key = _normalize_color(word.get("non_stroking_color"))
                    colour_chars[key] = colour_chars.get(key, 0) + len(word["text"])
                color = max(colour_chars.items(), key=lambda kv: kv[1])[0] \
                    if colour_chars else ""

                lines.append(
                    Line(
                        page=page_number,
                        index=index,
                        text=text,
                        size=_dominant_size(sizes),
                        max_size=max(sizes),
                        min_size=min(sizes),
                        bold=(bold_chars / total_chars) >= 0.5,
                        italic=(italic_chars / total_chars) >= 0.5,
                        x0=float(group[0]["x0"]),
                        top=float(group[0]["top"]),
                        color=color,
                        words=[w["text"] for w in group],
                        sizes=sizes,
                    )
                )
                index += 1

    _add_gap_above(lines)
    return lines


def _add_gap_above(lines: List[Line]) -> None:
    """Store the vertical distance between each line and its neighbours.

    The gap is set to 0 at a page boundary, because the distance between the
    last line of one page and the first line of the next says nothing about
    the layout of the text.
    """
    for position, line in enumerate(lines):
        if position == 0:
            line.gap_above = 0.0
            continue
        previous = lines[position - 1]
        same_page = previous.page == line.page
        line.gap_above = max(0.0, line.top - previous.top) if same_page else 0.0
    for position, line in enumerate(lines):
        if position + 1 >= len(lines):
            line.gap_below = 0.0
            continue
        following = lines[position + 1]
        same_page = following.page == line.page
        line.gap_below = max(0.0, following.top - line.top) if same_page else 0.0


# ---------------------------------------------------------------------------
# 5. Body size estimation
# ---------------------------------------------------------------------------

def estimate_body_size(lines: Sequence[Line]) -> float:
    """Guess the font size used for ordinary running text.

    The body size is the size that carries the most *characters* in the
    document, because a body font is used far more often than a title font.
    """
    if not lines:
        return 10.0
    weights: dict = {}
    for line in lines:
        key = round(line.size, 1)
        weights[key] = weights.get(key, 0) + max(1, len(line.text))
    best = max(weights.items(), key=lambda kv: (kv[1], -kv[0]))[0]
    return float(best)


def line_spacing(lines: Sequence[Line]) -> float:
    """Typical distance between two consecutive body lines.

    The *lower* quartile of the gaps is used rather than the median: most
    gaps are normal line spacing, while the few large ones are paragraph
    breaks. Using the lower quartile therefore gives the real line spacing
    and makes paragraph detection reliable.
    """
    gaps = [line.gap_above for line in lines if line.gap_above > 0]
    if not gaps:
        return 0.0
    gaps.sort()
    index = max(0, int(len(gaps) * 0.25) - 1)
    return float(gaps[index])


# ---------------------------------------------------------------------------
# 6. Heading detection  (task 2: split titles from their content)
# ---------------------------------------------------------------------------

def size_gap(line: Line, previous_line: Optional[Line] = None,
             next_line: Optional[Line] = None, body_size: float = 0.0) -> float:
    """The range between the font size of this line and the rest of the lines.

    The reference is the body font size of the document, so the result says
    how far this line stands out from the running text. When the body size
    is unknown the neighbouring lines are used instead.
    """
    if body_size:
        return line.size - body_size

    gaps: List[float] = []
    if previous_line is not None:
        gaps.append(line.size - previous_line.size)
    if next_line is not None:
        gaps.append(line.size - next_line.size)
    return min(gaps) if gaps else 0.0


def neighbour_gap(line: Line, previous_line: Optional[Line],
                  next_line: Optional[Line]) -> float:
    """How much bigger this line is than the lines directly around it."""
    gaps: List[float] = []
    if previous_line is not None:
        gaps.append(line.size - previous_line.size)
    if next_line is not None:
        gaps.append(line.size - next_line.size)
    return min(gaps) if gaps else 0.0


def passes_size_gap(line: Line, next_line: Optional[Line], body_size: float,
                    config: Config) -> bool:
    """True when the font size of the line is large enough for a heading.

    A heading stands out from the rest of the lines by at least
    ``config.min_size_gap`` points. One exception: a **bold** line that has
    the same size as the sentence that follows it is a heading in the body
    text, so it is accepted even without a range.
    """
    if config.min_size_gap <= 0:
        return True

    if size_gap(line, body_size=body_size) >= config.min_size_gap:
        return True

    if line.bold and next_line is not None \
            and abs(line.size - next_line.size) <= config.size_tolerance:
        return True

    return False


def score_heading(line: Line, body_size: float, next_line: Optional[Line],
                  spacing_value: float, config: Config,
                  previous_line: Optional[Line] = None
                  ) -> tuple[float, list[str]]:
    """Score how likely ``line`` is a title and explain the contributing rules.

    Returns
    -------
    (score, reasons)
        The numeric score and a human readable list of the rules that fired.
    """
    reasons: List[str] = []
    score = 0.0

    size = line.size
    ratio = size / body_size if body_size else 1.0

    # --- Rule A: clearly larger than the running text -----------------------
    if ratio >= config.large_size_ratio:
        score += 3.0
        reasons.append(f"size {size:.1f} is {ratio:.2f}x the body size")
    elif ratio >= config.size_ratio:
        score += 2.0
        reasons.append(f"size {size:.1f} is {ratio:.2f}x the body size")

    # --- Rule B: larger than the text that comes after it ------------------
    # A title is visually bigger than the sentence that follows it.
    if next_line is not None and size > next_line.size + config.size_tolerance:
        score += 1.5
        reasons.append(
            f"larger than the following text ({size:.1f} > {next_line.size:.1f})"
        )

    # --- Rule B2: the font size stands out from the rest of the lines ------
    # "the range between the header font size and the rest lines font size is
    # long" - a heading is noticeably bigger than the running text around it.
    local_gap = neighbour_gap(line, previous_line, next_line)
    if local_gap >= config.min_size_gap:
        score += 2.0
        reasons.append(
            f"stands out by {local_gap:.1f}pt from the surrounding text"
        )
    elif local_gap >= config.min_size_gap * 0.6:
        score += 0.8
        reasons.append(
            f"stands out slightly by {local_gap:.1f}pt from the surrounding text"
        )

    # --- Rule C: same size as the following sentence, but clearly a title --
    # "the font size equates with one word or sentence in font size" -> the
    # size alone is not decisive, so we look at the shape of the line.
    if next_line is not None and abs(size - next_line.size) <= config.size_tolerance:
        if line.bold:
            score += 1.5
            reasons.append("bold and the same size as the following sentence")
        elif line.word_count <= config.max_heading_words \
                and not line.ends_sentence(config.sentence_endings):
            score += 1.0
            reasons.append("short standalone line, same size as the following sentence")

    # --- Rule D: bold ------------------------------------------------------
    if line.bold:
        score += 1.0
        reasons.append("bold text")

    # --- Rule E: isolated by a large vertical gap --------------------------
    if spacing_value and line.gap_above >= spacing_value * config.gap_factor:
        score += 1.0
        reasons.append("isolated from the previous line by extra white space")

    # The colour of a line is judged later, in `_apply_color_rule`: a heading
    # must differ from the body text of its page, and that can only be decided
    # once the ordinary text of the page is known.

    # --- Rule F: title shaped (short, no terminal punctuation) -------------
    if line.word_count <= config.max_heading_words and len(line.text) <= config.max_heading_chars:
        if not line.ends_sentence(config.sentence_endings):
            score += 0.8
            reasons.append("short and without sentence punctuation")
    else:
        score -= 1.5
        reasons.append("too long to be a title")

    # --- Rule G: all caps --------------------------------------------------
    if line.is_upper_case and line.word_count <= config.max_heading_words:
        score += 0.5
        reasons.append("written in capitals")

    # --- Rule H: sentence-like, or smaller than the body text -------------
    if line.ends_sentence(config.sentence_endings):
        score -= 1.5
        reasons.append("ends like a sentence")
    if ratio < 0.95:
        score -= 2.0
        reasons.append("smaller than the body text (caption or footnote)")

    return score, reasons


#: Characters that only appear in mathematics. A line that contains one of
#: them is a formula, not a heading.
MATH_SYMBOLS = set("=<>≤≥≠≈±∓×÷∑∏∫√∞∂∇∈∉⊂⊃∪∩⇒⇔‖")

#: Signs that are also ordinary characters. They only count as mathematics
#: when they stand on their own, so "auto-associative" stays a normal title
#: while "a - b" is treated as a formula.
MATH_TOKENS = {"-", "+", "−", "*", "/", "−"}


def _has_math_symbols(text: str) -> bool:
    """True when a line carries a mathematical symbol or sign.

    ``"Equilibrium price = 30"`` and ``"W = X Y"`` are formulas, not
    headings. A hyphen inside a word (``"auto-associative"``) is not a sign.
    """
    stripped = text.strip()
    if not stripped:
        return False

    if any(ch in MATH_SYMBOLS for ch in stripped):
        return True

    tokens = stripped.split()
    if any(token in MATH_TOKENS for token in tokens):
        return True

    return False


def _starts_like_a_heading(text: str) -> bool:
    """True when a line begins the way a heading begins.

    A heading starts with a capital letter, a digit or an opening quote.
    A line that starts with a lower case letter ("type, attempting to ...")
    or with a symbol ("& the equilibrium quantity = 200") is the continuation
    of a sentence, not a heading.

    Scripts without a distinction between upper and lower case (Arabic, CJK,
    ...) are always accepted.
    """
    stripped = text.strip()
    if not stripped:
        return False

    first = stripped[0]
    if first.isdigit():
        return True
    if first.isalpha():
        # Reject a cased lower case letter, accept everything else.
        return not (first.islower() and first.upper() != first)
    # A quote or bracket may legitimately open a heading.
    return first in "\"'([{\u201c\u2018\u00ab"


def detect_headings(lines: Sequence[Line], config: Config) -> List[dict]:
    """Find the title lines, merge wrapped titles, resolve subtitles and
    assign hierarchy levels.

    The pipeline has four steps, in this order:

    1. **Score** every line with :func:`score_heading` and keep the lines
       that reach ``config.min_heading_score``. A line that is a single
       character is never kept.
    2. **Merge wrapped titles**: two titles on the same page that use nearly
       the same large font size and have no content between them are really
       one title broken over two lines.
    3. **Resolve subtitles**: a title that sits immediately below a *bigger*
       title is the subtitle of that title, not a section of its own.
    4. **Assign levels**: the remaining titles are ranked by font size, the
       biggest one becoming level 1.

    Returns a list of dicts with the keys ``index``, ``end_index``, ``text``,
    ``level``, ``score``, ``reasons``, ``role`` and ``parent``.
    """
    if not lines:
        return []

    body_size = config.body_size or estimate_body_size(lines)
    gap = line_spacing(lines)

    # --- Step 1: score every line ------------------------------------------
    candidates: List[dict] = []
    for position, line in enumerate(lines):
        if is_noise_line(line.text, config):
            continue  # noise lines are never allowed to become a title
        if not config.allow_single_char_title and _is_single_character(line):
            continue  # a lone letter or digit is never a title
        if not config.allow_math_headers and _has_math_symbols(line.text):
            continue  # a formula is never a title
        next_line = _next_meaningful_line(lines, position, config)
        previous_line = _previous_meaningful_line(lines, position, config)
        if not passes_size_gap(line, next_line, body_size, config):
            continue  # the font size does not stand out enough to be a heading
        score, reasons = score_heading(line, body_size, next_line, gap, config,
                                       previous_line)
        if score >= config.min_heading_score:
            candidates.append(
                {
                    "index": position,
                    "end_index": position,
                    "text": line.text,
                    "score": score,
                    "reasons": reasons,
                    "line": line,
                    "role": "title",
                    "parent": None,
                }
            )

    # --- Step 2: two big titles on one page = one wrapped title --------------
    candidates, _ = _merge_wrapped_titles(candidates, lines, body_size, config)

    # --- Step 3: drop the titles that cannot be a heading -------------------
    # This happens *before* the colour rule, so that a line that is not a
    # heading counts as ordinary text when the colour of the page is worked
    # out.
    _reject_invalid_titles(candidates, config)

    # --- Step 4: a heading has its own colour --------------------------------
    _apply_color_rule(candidates, lines, config)

    # --- Step 4b: a page where nothing stands out has no title ---------------
    _skip_pages_without_title(candidates, lines, config)

    # --- Step 4c: the highest font size of a page is its title ---------------
    _keep_largest_title_per_page(candidates, config)

    # --- Step 5: a smaller title right under a bigger one is a subtitle ------
    _resolve_subtitles(candidates, lines, body_size, config)

    # --- Step 6: rank the real titles by font size ---------------------------
    _assign_levels(candidates, body_size, config)
    return candidates


def _apply_color_rule(candidates: List[dict], lines: Sequence[Line],
                      config: Config) -> None:
    """A heading must not share the colour of the body text of its page.

    A heading is usually printed in its own colour while the running text of
    the page keeps the colour of the body. A line that has the colour *and*
    the size of the body text is therefore ordinary text and is dropped as a
    heading.

    Three things keep the rule from throwing away real headings:

    * the body text is taken from the lines of the page that are *not*
      headings, so a heading never votes for its own colour;
    * a heading that is in the colour of the body but clearly bigger than the
      body text is kept - it stands out by its size;
    * a page without ordinary text carries no colour information and is left
      alone.
    """
    if not config.use_color_signal:
        return

    # The lines that belong to a *surviving* heading are not body text. A
    # line that was already rejected is ordinary text and does count.
    heading_lines = set()
    for candidate in candidates:
        if candidate["role"] != "title":
            continue
        for index in range(candidate["index"], candidate["end_index"] + 1):
            heading_lines.add(index)

    # The colour and the size of the ordinary text of every page.
    body_colors: dict = {}
    body_sizes: dict = {}
    for line in lines:
        if not line.color or line.index in heading_lines:
            continue
        if is_noise_line(line.text, config):
            continue
        colors = body_colors.setdefault(line.page, {})
        colors[line.color] = colors.get(line.color, 0) + len(line.text)
        sizes = body_sizes.setdefault(line.page, {})
        key = round(line.size, 1)
        sizes[key] = sizes.get(key, 0) + len(line.text)

    for candidate in candidates:
        if candidate["role"] != "title":
            continue

        line = candidate["line"]
        colors = body_colors.get(line.page)
        sizes = body_sizes.get(line.page)
        if not colors or not sizes:
            continue  # no body text on this page -> no colour to compare with
        if not line.color:
            continue

        page_body = max(colors.items(), key=lambda kv: kv[1])[0]
        page_body_size = max(sizes.items(), key=lambda kv: kv[1])[0]

        if line.color != page_body:
            candidate["reasons"].append(
                "a different colour from the other text on the page"
            )
            continue

        # The colour of the body text: the line has to stand out by its size.
        if line.size - page_body_size >= config.min_size_gap:
            candidate["reasons"].append(
                "the colour of the body text, but bigger than the body text"
            )
            continue

        # The same exemption as the size rule: a bold line that has the size
        # of the sentence that follows it is a heading in the body text.
        next_line = _next_meaningful_line(lines, candidate["index"], config)
        if line.bold and next_line is not None \
                and abs(line.size - next_line.size) <= config.size_tolerance:
            candidate["reasons"].append(
                "bold and the same size as the following sentence"
            )
            continue

        candidate["role"] = "rejected"
        candidate["reasons"].append(
            "the same colour and the same size as the body text on the page"
        )
        # The lines that were merged into it are released as well.
        for child in candidates:
            if child.get("parent") == candidate["index"] \
                    and child["role"] == "continuation":
                child["role"] = "rejected-continuation"


def _skip_pages_without_title(candidates: List[dict], lines: Sequence[Line],
                              config: Config) -> None:
    """A page on which no line stands out has no title, so the page is skipped.

    The largest word or sentence of a page is not automatically its title. A
    page such as a definition slide, where every line has the same font size,
    or a table whose header row has the size of its rows, contains no line
    that meets the criteria of a title: nothing is bigger than the rest of
    the page by ``config.min_size_gap`` points. All candidates of such a page
    are rejected and become ordinary content again.

    The rule is judged per page:

    * the ordinary text of the page is every line that is not a surviving
      title candidate, not noise and not a single character ("P", "7");
    * if at least one candidate stands out from that text by
      ``config.min_size_gap`` points, the page has a real title and nothing
      changes (bold sub headings of the same page keep their place);
    * if the page has no ordinary text at all (a cover or a divider slide)
      there is nothing to compare with and the page is left alone.
    """
    if not config.skip_pages_without_title:
        return

    by_page: dict = {}
    for candidate in candidates:
        if candidate["role"] == "title":
            by_page.setdefault(candidate["line"].page, []).append(candidate)

    for page, page_titles in by_page.items():
        title_lines = set()
        for candidate in page_titles:
            for index in range(candidate["index"], candidate["end_index"] + 1):
                title_lines.add(index)

        sizes: dict = {}
        for line in lines:
            if line.page != page or line.index in title_lines:
                continue
            if is_noise_line(line.text, config) or _is_single_character(line):
                continue
            key = round(line.size, 1)
            sizes[key] = sizes.get(key, 0) + len(line.text)
        if not sizes:
            continue  # nothing to compare with -> leave the page alone

        page_body_size = max(sizes.items(), key=lambda kv: kv[1])[0]

        if any(c["line"].size - page_body_size >= config.min_size_gap
               for c in page_titles):
            continue  # at least one line stands out -> the page has a title

        for candidate in page_titles:
            candidate["role"] = "rejected"
            candidate["reasons"].append(
                "no line on the page stands out from its text by "
                f"{config.min_size_gap:g}pt, so the page has no title"
            )
            for child in candidates:
                if child.get("parent") == candidate["index"] \
                        and child["role"] == "continuation":
                    child["role"] = "rejected-continuation"


def _keep_largest_title_per_page(candidates: List[dict], config: Config) -> None:
    """The title of a page is the candidate with the highest font size.

    A slide or a page has one heading, and it is printed bigger than anything
    else that merely looks like a heading (a bold card label, a step number,
    a "01" list marker). Among the surviving title candidates of a page only
    those whose font size equals the highest one (within
    ``config.size_tolerance``) stay titles; the others are rejected and
    become ordinary content again. Lines that were merged into a kept title
    stay with it, and lines merged into a rejected title are released.
    """
    if not config.largest_title_per_page:
        return

    biggest: dict = {}
    for candidate in candidates:
        if candidate["role"] != "title":
            continue
        page = candidate["line"].page
        biggest[page] = max(biggest.get(page, 0.0), candidate["line"].size)

    for candidate in candidates:
        if candidate["role"] != "title":
            continue
        line = candidate["line"]
        if line.size >= biggest[line.page] - config.size_tolerance:
            continue
        candidate["role"] = "rejected"
        candidate["reasons"].append(
            f"not the highest font size of page {line.page} "
            f"({line.size:g} < {biggest[line.page]:g})"
        )
        for child in candidates:
            if child.get("parent") == candidate["index"] \
                    and child["role"] == "continuation":
                child["role"] = "rejected-continuation"


def _reject_invalid_titles(candidates: List[dict], config: Config) -> None:
    """Reject the titles that cannot be a heading.

    Two rules are applied to the *finished* title text (after a wrapped title
    has been merged):

    * it must start the way a heading starts - a capital letter, a digit or
      an opening quote. A line such as "type, attempting to overcome several
      known problems" is the second half of a sentence, not a heading.
    * it must not be longer than ``config.max_heading_words`` words. A title
      that runs to many words is a sentence, not a heading.

    A rejected candidate becomes ordinary content again, and the lines that
    were merged into it are released as well.
    """
    for candidate in candidates:
        if candidate["role"] != "title":
            continue

        reason = None
        if config.require_heading_start and not _starts_like_a_heading(candidate["text"]):
            reason = "does not start like a heading"
        elif title_word_count(candidate["text"], config.merge_connector_words) \
                > config.max_heading_words:
            reason = (f"is longer than {config.max_heading_words} words "
                      f"({title_word_count(candidate['text'], config.merge_connector_words)})")

        if reason is None:
            continue

        candidate["role"] = "rejected"
        candidate["reasons"].append(reason)
        # The lines that were merged into it are released as well.
        for child in candidates:
            if child.get("parent") == candidate["index"] \
                    and child["role"] == "continuation":
                child["role"] = "rejected-continuation"


def _is_single_character(line: Line) -> bool:
    """True when the line holds nothing but a single character.

    Stray letters and digits ("A", "7") are usually list markers or artefacts,
    never headings.
    """
    return len(line.text.strip()) == 1


def _merge_wrapped_titles(candidates: List[dict], lines: Sequence[Line],
                          body_size: float, config: Config
                          ) -> tuple[List[dict], set]:
    """Merge a title that is wrapped over two lines into a single title.

    A heading is sometimes written over two lines::

        Introduction to Machine
        Learning

    Both lines look like a title of their own: they sit on the same page,
    they use nearly the same (large) font size and no content separates
    them. Such a pair is therefore treated as **one** title.

    The merged title keeps the text of both lines, separated by a space.

    Returns
    -------
    (candidates, continuation_indices)
        The candidate list (the absorbed candidate is marked with the role
        ``"continuation"``) and the set of line indices that were folded
        into a title.
    """
    if not config.merge_wrapped_titles:
        return candidates, set()

    high_size = body_size * config.merge_min_ratio
    merged: List[dict] = []
    continuations: set = set()
    last_title: Optional[dict] = None

    for candidate in candidates:
        # A title that was absorbed earlier stays the target, so a title
        # wrapped over three lines is merged into a single title as well.
        if last_title is not None and _can_merge_titles(
            last_title, candidate, lines, high_size, config
        ):
            last_title["text"] = f"{last_title['text']} {candidate['text']}".strip()
            last_title["end_index"] = candidate["end_index"]
            last_title["reasons"].append(
                "merged with the following title (same page, similar large font size)"
            )
            candidate["role"] = "continuation"
            candidate["parent"] = last_title["index"]
            continuations.add(candidate["index"])
            merged.append(candidate)
            continue

        last_title = candidate
        merged.append(candidate)

    return merged, continuations


def _can_merge_titles(previous: dict, candidate: dict, lines: Sequence[Line],
                      high_size: float, config: Config) -> bool:
    """True when two titles should be treated as one wrapped title."""
    # They must be on the same page.
    if previous["line"].page != candidate["line"].page:
        return False
    # Their font sizes must be nearly the same.
    if abs(previous["line"].size - candidate["line"].size) > config.merge_size_tolerance:
        return False
    # Both must be large compared to the running text.
    if previous["line"].size < high_size or candidate["line"].size < high_size:
        return False
    # And no real content may separate them, otherwise they are two
    # different sections that happen to share a font size.
    if _has_body_text_between(lines, previous["end_index"],
                              candidate["index"], config):
        return False
    return True


def _next_meaningful_line(lines: Sequence[Line], position: int,
                           config: Config) -> Optional[Line]:
    """The next line that is neither noise nor empty."""
    for candidate in lines[position + 1:]:
        if not candidate.text.strip():
            continue
        if is_noise_line(candidate.text, config):
            continue
        return candidate
    return None


def _previous_meaningful_line(lines: Sequence[Line], position: int,
                               config: Config) -> Optional[Line]:
    """The line above that is neither noise nor empty."""
    for candidate in reversed(lines[:position]):
        if not candidate.text.strip():
            continue
        if is_noise_line(candidate.text, config):
            continue
        return candidate
    return None


def _resolve_subtitles(candidates: List[dict], lines: Sequence[Line],
                       body_size: float, config: Config) -> None:
    """Mark titles that are really the subtitle of the title above them.

    A subtitle is a title that

    * sits directly under a bigger title (no body text in between),
    * uses a smaller font than that title,
    * but is still bigger than the body text.

    Such a line becomes the ``subtitle`` of its parent instead of opening a
    new section.
    """
    if not config.attach_subtitles:
        return

    # Lines that were merged into a title are part of that title; they are
    # neither a subtitle nor a possible parent.
    continuation_indices = {
        c["index"] for c in candidates if c["role"] == "continuation"
    }

    # The parent of a candidate is the closest preceding *title*; a line that
    # was itself demoted to a subtitle does not become a parent.
    last_title: Optional[dict] = None

    for candidate in candidates:
        # Only a real title can be a subtitle or a parent. A continuation
        # belongs to its title, a rejected line is ordinary content.
        if candidate["role"] != "title":
            continue
        if last_title is None:
            last_title = candidate
            continue

        parent_line = last_title["line"]
        child_line = candidate["line"]

        # A subtitle always lives on the same page as its title.
        if child_line.page != parent_line.page:
            last_title = candidate
            continue
        # The subtitle must be clearly smaller than the title above it ...
        if child_line.size > parent_line.size * config.subtitle_max_ratio:
            last_title = candidate
            continue
        # ... but still clearly bigger than the running text ...
        if child_line.size <= body_size * config.subtitle_min_ratio:
            last_title = candidate
            continue
        # ... and it must look like a subtitle, not like a sentence ...
        if child_line.word_count > config.max_heading_words:
            last_title = candidate
            continue
        if child_line.ends_sentence(config.sentence_endings):
            last_title = candidate
            continue
        # ... and no real content may separate the two.
        if _has_body_text_between(lines, last_title["end_index"],
                                  candidate["index"], config,
                                  continuation_indices):
            last_title = candidate
            continue

        candidate["role"] = "subtitle"
        candidate["parent"] = last_title["index"]
        last_title.setdefault("children", []).append(candidate["index"])
        # The parent stays the same: a second subtitle line also belongs to it.


def _has_body_text_between(lines: Sequence[Line], first: int, second: int,
                            config: Config,
                            skip_indices: Optional[set] = None) -> bool:
    """True when ordinary (non-noise, non-empty) text sits between two lines.

    ``skip_indices`` lists lines that belong to a title (a wrapped title) and
    therefore do not count as content.
    """
    skip_indices = skip_indices or set()
    for line in lines[first + 1:second]:
        if not line.text.strip():
            continue
        if line.index in skip_indices:
            continue
        if is_noise_line(line.text, config):
            continue
        return True
    return False


def _assign_levels(candidates: List[dict], body_size: float, config: Config
                   ) -> None:
    """Give every real title a hierarchy level, based on its font size.

    The biggest font size becomes level 1, the next distinct size level 2,
    and so on. A title that uses the body size but is bold is a *sub
    heading* and therefore gets the deepest level.
    """
    titles = [c for c in candidates if c["role"] == "title"]
    if not titles:
        return

    # Group the heading sizes into levels; sizes that are nearly equal
    # (within the tolerance) belong to the same level. Only sizes that are
    # bigger than the body text define a level of their own.
    sizes = sorted(
        {
            round(c["line"].size, 1)
            for c in titles
            if c["line"].size > body_size + config.size_tolerance
        },
        reverse=True,
    )
    representatives: List[float] = []
    for size in sizes:
        if representatives and abs(representatives[-1] - size) <= config.size_tolerance:
            continue
        representatives.append(size)

    # A title in the body size (a bold sub heading) sits one level below the
    # smallest real title level.
    deepest = len(representatives) + 1

    # Every distinct size maps to the level of the closest (not larger)
    # representative, so e.g. 16.0 and 16.2 both become level 2.
    level_by_size = {
        size: _level_for_size(size, representatives) for size in sizes
    }

    for candidate in candidates:
        if candidate["role"] != "title":
            continue
        size = round(candidate["line"].size, 1)
        if size in level_by_size:
            candidate["level"] = level_by_size[size]
        else:
            # Bold text in the body size is a sub heading -> deepest level.
            candidate["level"] = deepest

    # A subtitle belongs to its title, so it shares the level of its parent.
    # The same is true for a line that was merged into a wrapped title.
    for candidate in candidates:
        if candidate["role"] in ("subtitle", "continuation"):
            parent = next(
                (c for c in candidates if c["index"] == candidate.get("parent")), None
            )
            candidate["level"] = parent["level"] if parent else deepest
        elif candidate["role"] in ("rejected", "rejected-continuation"):
            candidate["level"] = 0


def _level_for_size(size: float, representatives: Sequence[float]) -> int:
    """Level number of a font size, given the distinct sizes (biggest first).

    A size belongs to the level of the largest representative that is not
    smaller than it, so that 16.0 and 16.2 share one level.
    """
    for index, representative in enumerate(representatives):
        if size >= representative - 0.05:
            return index + 1
    return len(representatives)


# ---------------------------------------------------------------------------
# 7. Section building
# ---------------------------------------------------------------------------

def build_sections(lines: Sequence[Line], headings: Sequence[dict],
                   config: Config) -> List[Section]:
    """Group the lines into sections using the detected headings.

    A heading opens a new section; everything until the next heading becomes
    its body. Noise lines are removed and subtitles are attached to their
    title instead of opening a section of their own.
    """
    body_size = config.body_size or estimate_body_size(lines)
    title_by_index = {
        h["index"]: h for h in headings if h["role"] == "title"
    }
    subtitle_by_index = {
        h["index"]: h for h in headings if h["role"] == "subtitle"
    }
    # Lines that were folded into a wrapped title: they are part of the
    # title text and must not appear again in the body. When the title was
    # rejected, its lines are released and become ordinary content again.
    rejected_indices = {
        h["index"] for h in headings if h["role"] == "rejected"
    }
    continuation_indices = {
        h["index"] for h in headings
        if h["role"] == "continuation" and h.get("parent") not in rejected_indices
    }

    sections: List[Section] = []
    current: Optional[Section] = None
    current_body: List[str] = []

    # Text that appears before the first title (a cover page or an abstract)
    # is kept in an unnamed section instead of being thrown away.
    preamble: List[str] = []
    preamble_spacing = line_spacing(lines) or 0.0
    preamble_last_top: Optional[float] = None

    # The typical distance between two consecutive body lines. A bigger jump
    # means the author started a new paragraph.
    spacing = line_spacing(lines) or 0.0
    first_line_in_section = True

    def flush() -> None:
        """Close the open section and store its body text."""
        if current is None:
            return
        current.body = "\n".join(current_body).strip()
        current.paragraphs = [
            p.strip() for p in re.split(r"\n\s*\n", current.body) if p.strip()
        ]
        sections.append(current)

    def add_body_line(text: str, gap_above: float) -> None:
        """Append a content line, starting a new paragraph after a big gap.

        ``gap_above`` is the distance between this line and the line directly
        above it *in the PDF*. Using that value (rather than the distance to
        the previous kept line) means a removed noise line does not create a
        false paragraph break.
        """
        nonlocal first_line_in_section
        if not first_line_in_section and spacing:
            if gap_above > spacing * config.paragraph_gap_factor:
                current_body.append("")  # blank line = paragraph break
        current_body.append(text)
        first_line_in_section = False

    position = 0
    while position < len(lines):
        line = lines[position]

        # --- noise: remove the line, never let it become a title -------------
        if is_noise_line(line.text, config):
            if not config.drop_noise_lines and current is not None:
                add_body_line(line.text, line.gap_above)
            position += 1
            continue

        # --- a title starts a new section -------------------------------------
        if position in title_by_index:
            heading = title_by_index[position]
            flush()
            current_body = []
            first_line_in_section = True

            title = heading.get("text", line.text)
            title = strip_noise_prefix(title, config) if config.strip_noise_prefix else title
            current = Section(
                title=title,
                level=heading.get("level", 1),
                page=line.page,
                title_word_count=title_word_count(
                    title, config.merge_connector_words),
            )
            position += 1
            continue

        # --- a line merged into a wrapped title: already part of the title ---
        if position in continuation_indices:
            position += 1
            continue

        # --- a subtitle belongs to the title above it ------------------------
        if position in subtitle_by_index:
            heading = subtitle_by_index[position]
            parent = heading.get("parent")
            parent_heading = title_by_index.get(parent)
            if current is not None and parent_heading is not None \
                    and parent_heading["index"] < position:
                text = strip_noise_prefix(line.text, config) if config.strip_noise_prefix else line.text
                current.subtitle = f"{current.subtitle} {text}".strip() \
                    if current.subtitle else text
            position += 1
            continue

        # --- ordinary content -------------------------------------------------
        if current is not None:
            add_body_line(line.text, line.gap_above)
        else:
            # Text before the first title: keep it as the preamble.
            if preamble_last_top is not None and preamble_spacing:
                if line.gap_above > preamble_spacing * config.paragraph_gap_factor:
                    preamble.append("")
            preamble.append(line.text)
            preamble_last_top = line.top
        position += 1

    flush()

    # Store the preamble (cover page / abstract) as an untitled first section.
    if preamble:
        text = "\n".join(preamble).strip()
        if text:
            sections.insert(0, Section(
                title=config.preamble_title,
                level=0,
                page=1,
                body=text,
                paragraphs=[p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()],
            ))

    return sections


# ---------------------------------------------------------------------------
# 8. Public API
# ---------------------------------------------------------------------------

def sectionize(pdf_path: str | Path, config: Optional[Config] = None
               ) -> List[Section]:
    """Split a PDF into sections.

    Parameters
    ----------
    pdf_path:
        Path of the PDF file.
    config:
        Optional :class:`Config` with the detection thresholds.

    Returns
    -------
    List[Section]
        One entry per detected title, with its body text.
    """
    config = config or Config()
    lines = extract_lines(pdf_path)
    headings = detect_headings(lines, config)
    return build_sections(lines, headings, config)


# ---------------------------------------------------------------------------
# 9. Output helpers
# ---------------------------------------------------------------------------

def write_json(sections: Sequence[Section], path: str | Path) -> Path:
    """Save the sections as a JSON file."""
    target = Path(path)
    target.write_text(
        json.dumps([s.to_dict() for s in sections], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return target


def write_text(sections: Sequence[Section], path: str | Path) -> Path:
    """Save the sections as a plain text file."""
    target = Path(path)
    blocks = []
    for section in sections:
        blocks.append(
            f"{'#' * max(1, section.level)} {section.title}\n"
            f"{section.subtitle + chr(10) if section.subtitle else ''}"
            f"{section.body}\n"
        )
    target.write_text("\n".join(blocks), encoding="utf-8")
    return target


def write_markdown(sections: Sequence[Section], path: str | Path) -> Path:
    """Save the sections as a Markdown file."""
    target = Path(path)
    blocks = []
    for section in sections:
        blocks.append(f"{'#' * max(1, min(6, section.level))} {section.title}")
        if section.subtitle:
            blocks.append(f"*{section.subtitle}*")
        if section.body:
            blocks.append(section.body)
        blocks.append("")
    target.write_text("\n\n".join(blocks), encoding="utf-8")
    return target


def format_plain(sections: Sequence[Section]) -> str:
    """Render the sections for the terminal."""
    if not sections:
        return "No sections were detected."
    out = []
    for number, section in enumerate(sections, start=1):
        out.append("=" * 72)
        out.append(f"[{number}] (level {section.level}, page {section.page}, "
                   f"{section.title_word_count} title words) {section.title}")
        if section.subtitle:
            out.append(f"    -- {section.subtitle}")
        out.append("-" * 72)
        out.append(section.body or "(empty)")
        out.append("")
    return "\n".join(out)


def print_explanation(pdf_path: str | Path, config: Optional[Config] = None) -> None:
    """Print, for every line, how the sectionizer judged it.

    This is the debugging aid for tuning the thresholds in :class:`Config`.
    """
    config = config or Config()
    lines = extract_lines(pdf_path)
    body_size = config.body_size or estimate_body_size(lines)
    headings = detect_headings(lines, config)
    by_index = {h["index"]: h for h in headings}

    print(f"Detected body font size: {body_size:.1f} pt\n")
    for line in lines:
        heading = by_index.get(line.index)
        if heading is None:
            marker = "noise" if is_noise_line(line.text, config) else "body "
            detail = ""
        else:
            marker = f"L{heading['level']}   "
            if heading.get("role") == "subtitle":
                marker = f"L{heading['level']}sub"
            detail = f"  <- {', '.join(heading['reasons'])}"
        print(
            f"{marker} p{line.page} size={line.size:>5.1f} "
            f"bold={str(line.bold):<5} | {line.text[:58]}{detail}"
        )


# ---------------------------------------------------------------------------
# 9b. Accuracy evaluator  (compare the detected titles with the real ones)
# ---------------------------------------------------------------------------
#
# The evaluator needs the *real* titles of each PDF (the "ground truth"),
# written by a human. It runs the sectionizer on the PDF, compares the titles
# it found with the real ones and reports:
#
#   correct  (TP)  a detected title that is a real title
#   extra    (FP)  a detected title that is NOT a real title      -> error
#   missed   (FN)  a real title the tool did not find             -> error
#
#   precision = correct / detected
#   recall    = correct / expected
#   accuracy  = correct / (correct + extra + missed)
#   error     = 100 - accuracy
#
# Ground truth can be given in two ways:
#
# 1. A JSON file passed to ``--evaluate``::
#
#        {"lecture1.pdf": ["Introduction", "Supply and Demand"],
#         "lecture2.pdf": [{"title": "Market Equilibrium", "page": 3}]}
#
# 2. A text file next to each PDF (``lecture1.titles.txt``), one title per
#    line, optionally followed by ``| page``. Used when ``--evaluate`` has no
#    value. Blank lines and lines starting with ``#`` are ignored.

#: A detected title and a real title are "the same" when their normalised
#: texts are at least this similar (1.0 = identical).
DEFAULT_MATCH_THRESHOLD = 0.85


@dataclass
class FileEvaluation:
    """The accuracy of the sectionizer on one PDF."""

    pdf: str
    expected: int
    detected: int
    correct: int
    missed: List[str] = field(default_factory=list)   # real, not found
    extra: List[str] = field(default_factory=list)    # found, not real

    @property
    def errors(self) -> int:
        return len(self.missed) + len(self.extra)

    @property
    def precision(self) -> float:
        return 100.0 * self.correct / self.detected if self.detected else (
            100.0 if not self.expected else 0.0)

    @property
    def recall(self) -> float:
        return 100.0 * self.correct / self.expected if self.expected else (
            100.0 if not self.detected else 0.0)

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    @property
    def accuracy(self) -> float:
        total = self.correct + self.errors
        return 100.0 * self.correct / total if total else 100.0

    @property
    def error_rate(self) -> float:
        return 100.0 - self.accuracy


def _comparable_title(text: str, config: Config) -> str:
    """A title reduced to what matters when two titles are compared.

    Case, punctuation and a "Chapter 3:" prefix are ignored, so
    "Chapter 3: Supply & Demand" equals "supply demand".
    """
    cleaned = strip_noise_prefix(text, config).lower()
    return re.sub(r"[\W_]+", " ", cleaned).strip()


def load_ground_truth(path: str | Path) -> dict:
    """Read a JSON ground-truth file.

    Returns ``{pdf file name: [(title, page or None), ...]}``.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    truth: dict = {}
    for name, items in raw.items():
        entries = []
        for item in items:
            if isinstance(item, dict):
                entries.append((str(item["title"]), item.get("page")))
            else:
                entries.append((str(item), None))
        truth[Path(name).name] = entries
    return truth


def _load_sidecar_truth(pdf_path: Path) -> Optional[List[tuple]]:
    """Read ``<pdf name>.titles.txt`` that sits next to a PDF, if it exists."""
    sidecar = pdf_path.with_name(pdf_path.stem + ".titles.txt")
    if not sidecar.exists():
        return None
    entries: List[tuple] = []
    for raw_line in sidecar.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        title, _, page = line.partition("|")
        page = page.strip()
        entries.append((title.strip(), int(page) if page.isdigit() else None))
    return entries


def evaluate_titles(pdf_name: str, detected: Sequence[Section],
                    expected: Sequence[tuple], config: Config,
                    threshold: float = DEFAULT_MATCH_THRESHOLD
                    ) -> FileEvaluation:
    """Compare the detected sections with the real titles of one PDF.

    Every real title can be matched by at most one detected title (and the
    other way round). The best matches are paired first. When the real title
    has a page number, the detected title must be on that page.
    """
    found = [s for s in detected if s.level > 0 and s.title.strip()]

    pairs = []
    for e_index, (e_title, e_page) in enumerate(expected):
        e_key = _comparable_title(e_title, config)
        for d_index, section in enumerate(found):
            if e_page is not None and section.page != e_page:
                continue
            ratio = SequenceMatcher(
                None, e_key, _comparable_title(section.title, config)
            ).ratio()
            if ratio >= threshold:
                pairs.append((ratio, e_index, d_index))

    pairs.sort(reverse=True)
    used_expected: set = set()
    used_found: set = set()
    for _, e_index, d_index in pairs:
        if e_index in used_expected or d_index in used_found:
            continue
        used_expected.add(e_index)
        used_found.add(d_index)

    return FileEvaluation(
        pdf=pdf_name,
        expected=len(expected),
        detected=len(found),
        correct=len(used_expected),
        missed=[t for i, (t, _) in enumerate(expected) if i not in used_expected],
        extra=[s.title for i, s in enumerate(found) if i not in used_found],
    )


def evaluate_files(pdf_paths: Sequence[Path], truth_source: str,
                   config: Config, threshold: float = DEFAULT_MATCH_THRESHOLD
                   ) -> List[FileEvaluation]:
    """Run the sectionizer on every PDF and score it against the real titles.

    ``truth_source`` is the path of a JSON ground-truth file, or ``"auto"``
    to read ``<pdf name>.titles.txt`` next to each PDF. A PDF without ground
    truth is skipped with a warning.
    """
    truth = None if truth_source == "auto" else load_ground_truth(truth_source)

    results: List[FileEvaluation] = []
    for pdf_path in pdf_paths:
        expected = (_load_sidecar_truth(pdf_path) if truth is None
                    else truth.get(pdf_path.name))
        if expected is None:
            print(f"Skipped {pdf_path.name}: no real titles were given for it.",
                  file=sys.stderr)
            continue
        sections = sectionize(pdf_path, config)
        results.append(
            evaluate_titles(pdf_path.name, sections, expected, config, threshold)
        )
    return results


def format_evaluation(results: Sequence[FileEvaluation]) -> str:
    """Render the accuracy report: one block per PDF and an overall total."""
    if not results:
        return "Nothing to evaluate."

    out: List[str] = []
    for r in results:
        out.append("=" * 72)
        out.append(f"{r.pdf}")
        out.append("-" * 72)
        out.append(f"  real titles: {r.expected}   detected: {r.detected}   "
                   f"correct: {r.correct}")
        out.append(f"  accuracy: {r.accuracy:.1f}%   error: {r.error_rate:.1f}%   "
                   f"(precision {r.precision:.1f}%, recall {r.recall:.1f}%, "
                   f"F1 {r.f1:.1f}%)")
        if r.missed:
            out.append(f"  missed ({len(r.missed)}) - real titles not found:")
            out.extend(f"    - {t}" for t in r.missed)
        if r.extra:
            out.append(f"  extra ({len(r.extra)}) - found but not real titles:")
            out.extend(f"    - {t}" for t in r.extra)
        out.append("")

    total = FileEvaluation(
        pdf="OVERALL",
        expected=sum(r.expected for r in results),
        detected=sum(r.detected for r in results),
        correct=sum(r.correct for r in results),
        missed=[m for r in results for m in r.missed],
        extra=[e for r in results for e in r.extra],
    )
    out.append("=" * 72)
    out.append(f"OVERALL ({len(results)} PDF files)")
    out.append("-" * 72)
    out.append(f"  real titles: {total.expected}   detected: {total.detected}   "
               f"correct: {total.correct}   missed: {len(total.missed)}   "
               f"extra: {len(total.extra)}")
    out.append(f"  ACCURACY: {total.accuracy:.1f}%   ERROR: {total.error_rate:.1f}%")
    out.append(f"  precision {total.precision:.1f}%   recall {total.recall:.1f}%   "
               f"F1 {total.f1:.1f}%")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# 10. Command line interface
# ---------------------------------------------------------------------------

def _make_console_safe() -> None:
    """Let the tool print any text to a Windows console.

    The default console encoding (cp1252) cannot represent every character a
    PDF may contain. Switching to UTF-8 with a replacement character keeps
    the program running instead of crashing with a UnicodeEncodeError.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point of the command line tool."""
    _make_console_safe()

    parser = argparse.ArgumentParser(
        description="Split a PDF into sections using font-size based title detection."
    )
    parser.add_argument("pdf", nargs="+",
                        help="path of the PDF file (several files with --evaluate)")
    parser.add_argument("--evaluate", nargs="?", const="auto", metavar="TRUTH",
                        help="measure the accuracy against the real titles: a "
                             "JSON file {pdf name: [titles]}, or no value to "
                             "read '<pdf name>.titles.txt' next to each PDF")
    parser.add_argument("--match-threshold", type=float,
                        default=DEFAULT_MATCH_THRESHOLD,
                        help="how similar two titles must be to count as the "
                             "same, 0-1 (default 0.85)")
    parser.add_argument("-o", "--output", help="write the result to this file")
    parser.add_argument(
        "-f", "--format", default="text",
        choices=["text", "json", "markdown", "md"], help="output format",
    )
    parser.add_argument("--body-size", type=float, help="override the body font size")
    parser.add_argument("--size-ratio", type=float, default=Config.size_ratio,
                        help="minimum title/body size ratio (default 1.10)")
    parser.add_argument("--large-size-ratio", type=float, default=Config.large_size_ratio,
                        help="definitely-a-title size ratio (default 1.22)")
    parser.add_argument("--min-score", type=float, default=Config.min_heading_score,
                        help="minimum heading score (default 3.0)")
    parser.add_argument("--max-words", type=int, default=Config.max_heading_words,
                        help="a title never exceeds this many words (default 9)")
    parser.add_argument("--allow-math", action="store_true",
                        help="allow lines with mathematical symbols to be titles")
    parser.add_argument("--min-size-gap", type=float, default=Config.min_size_gap,
                        help="how many points a title must stand out from the "
                             "surrounding text (default 1.5)")
    parser.add_argument("--no-color", action="store_true",
                        help="ignore the colour of the text when looking for titles")
    parser.add_argument("--keep-flat-pages", action="store_true",
                        help="do not skip pages on which no line stands out "
                             "from the rest of the page")
    parser.add_argument("--keep-small-titles", action="store_true",
                        help="do not restrict the title of a page to the "
                             "highest font size of that page")
    parser.add_argument("--keep-noise", action="store_true",
                        help="keep 'Chapter 3' style lines in the body text")
    parser.add_argument("--no-subtitles", action="store_true",
                        help="do not attach subtitles to their title")
    parser.add_argument("--extra-noise", action="append", default=[],
                        metavar="REGEX", help="additional noise regex (repeatable)")
    parser.add_argument("--drop-preamble", action="store_true",
                        help="discard the text that appears before the first title")
    parser.add_argument("--explain", action="store_true",
                        help="also print why each title was detected")
    args = parser.parse_args(argv)

    config = Config(
        body_size=args.body_size,
        size_ratio=args.size_ratio,
        large_size_ratio=args.large_size_ratio,
        min_heading_score=args.min_score,
        max_heading_words=args.max_words,
        allow_math_headers=args.allow_math,
        min_size_gap=args.min_size_gap,
        use_color_signal=not args.no_color,
        skip_pages_without_title=not args.keep_flat_pages,
        largest_title_per_page=not args.keep_small_titles,
        drop_noise_lines=not args.keep_noise,
        attach_subtitles=not args.no_subtitles,
        preamble_title="" if args.drop_preamble else Config.preamble_title,
        extra_noise_patterns=list(args.extra_noise),
    )

    pdf_paths = [Path(p) for p in args.pdf]
    for candidate in pdf_paths:
        if not candidate.exists():
            print(f"File not found: {candidate}", file=sys.stderr)
            return 1

    if args.evaluate:
        results = evaluate_files(pdf_paths, args.evaluate, config,
                                 args.match_threshold)
        print(format_evaluation(results))
        return 0

    if len(pdf_paths) > 1:
        print("Give one PDF, or use --evaluate to score several.", file=sys.stderr)
        return 1
    pdf_path = pdf_paths[0]

    sections = sectionize(pdf_path, config)

    if args.explain:
        print_explanation(pdf_path, config)

    if args.output:
        out = Path(args.output)
        if args.format == "json":
            write_json(sections, out)
        elif args.format in ("markdown", "md"):
            write_markdown(sections, out)
        else:
            write_text(sections, out)
        print(f"Wrote {len(sections)} sections to {out}")
    else:
        print(format_plain(sections))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())