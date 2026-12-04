"""
pdf_extractor_langchain — LangChain bridge for pdf_extractor
==============================================================
Optional adapter layer. pdf_extractor.py stays framework-agnostic (no
LangChain import, no RAG-specific assumptions) — this module is where that
gets bridged to LangChain's Document shape, for anyone building a
LangChain/Chroma-based ingestion pipeline specifically.

What this adds on top of raw pdf_extractor output:

1. SEMANTIC SECTIONING — groups raw elements (paragraph/heading/table/...)
   into logical sections: a heading plus everything under it until the next
   heading. A lone heading (e.g. "SPEED DIE RULES") is nearly meaningless
   as a standalone retrieval unit; a heading plus its body is a complete,
   self-sufficient thought. This also means each section's embedded text
   starts with its own heading — a zero-cost, structural version of
   "contextual retrieval" (no LLM call needed to know what a chunk is
   about, if it says so in its own first line).

2. SUBJECT + FILE METADATA — every section carries `source` (the file it
   came from) and `subject` (derived from directory structure: expects
   PDFs organized as <root>/<subject>/<file>.pdf). This is what makes
   "summarize this one file" or "summarize this whole subject" a metadata
   filter at query time, rather than a similarity search.

USAGE
-----
    from pdf_extractor_langchain import extract_directory_as_documents

    documents = list(extract_directory_as_documents(
        "data",                      # expects data/<subject>/<file>.pdf
        verify_numbers="always",
        auto_correct_numbers=True,
    ))
    chunks = text_splitter.split_documents(documents)

NOT YET INCLUDED (future work, discussed but out of scope for this pass):
  - Chapter/book-level summarization (for whole-subject/whole-book asks)
  - Small-to-big expansion at retrieval time
  - Contextual-retrieval LLM enrichment
  - HyDE (query-time technique — different axis entirely, see conversation)
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterator, Literal

from langchain_core.documents import Document

from pdf_extractor import extract_directory

# A "heading" needs at least this many alphanumeric characters to count as
# a real section boundary. Filters out scan/OCR artifacts that occasionally
# get misclassified as headings due to inflated font-size metadata (a real
# case found in testing: a lone "/" character detected as a 22pt heading).
_MIN_HEADING_ALNUM_CHARS = 3


# Safety net for documents where heading detection misses most/all real
# section breaks (common when headers are same-size-as-body bold/all-caps
# text rather than a distinctly larger font — confirmed in testing on a
# real document where only 2 of ~18 actual section headers were detected).
# Without this, a heading-detection miss can silently merge an entire
# multi-page document into one giant section. This doesn't fix detection
# accuracy — it just bounds the worst case so a miss degrades into a few
# oversized (but still splitter-able) sections instead of one mega-blob.
_MAX_SECTION_CHARS = 3000
_MAX_SECTION_PAGES = 3


def _is_meaningful_heading(text: str) -> bool:
    alnum_count = sum(1 for c in text if c.isalnum())
    return alnum_count >= _MIN_HEADING_ALNUM_CHARS


def group_into_sections(elements: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Group a single file's content-mode elements into semantic sections:
    a heading plus everything under it until the next heading.

    Elements are expected in reading order (as pdf_extractor produces them).
    Any content appearing before the first real heading — or in a document
    with no headings at all — becomes a headerless leading section rather
    than being dropped.

    Each returned section dict:
        {
            "heading":    str | None,
            "content":    str,   # heading (if any) + body, joined for embedding
            "page_start": int,
            "page_end":   int,
            "types":      list[str],   # distinct element types present
            "flags":      list[dict],  # flattened from all constituent elements
        }
    """
    sections: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None

    def start_section(heading: str | None) -> dict[str, Any]:
        return {
            "heading": heading,
            "_body_parts": [heading] if heading else [],
            "page_start": None,
            "page_end": None,
            "types": [],
            "flags": [],
        }

    def close(section: dict[str, Any]) -> dict[str, Any]:
        return {
            "heading":    section["heading"],
            "content":    "\n\n".join(p for p in section["_body_parts"] if p),
            "page_start": section["page_start"],
            "page_end":   section["page_end"],
            "types":      section["types"],
            "flags":      section["flags"],
        }

    for el in elements:
        is_heading = (
            el.get("block_type") == "heading"
            and _is_meaningful_heading(el.get("content", ""))
        )

        # Force a break if the open section has grown past the safety
        # bound without a real heading showing up — see _MAX_SECTION_CHARS.
        if not is_heading and current is not None:
            body_len   = sum(len(p) for p in current["_body_parts"])
            page_span  = (
                (current["page_end"] - current["page_start"] + 1)
                if current["page_start"] is not None else 0
            )
            if body_len > _MAX_SECTION_CHARS or page_span > _MAX_SECTION_PAGES:
                sections.append(close(current))
                current = None  # next element starts a fresh headerless section

        if is_heading:
            if current is not None:
                sections.append(close(current))
            current = start_section(el["content"])
        else:
            if current is None:
                current = start_section(None)  # headerless leading section
            content = el.get("content")
            if isinstance(content, str) and content.strip():
                current["_body_parts"].append(content)

        if current is not None:
            page = el.get("page_num")
            if page is not None:
                current["page_start"] = page if current["page_start"] is None else min(current["page_start"], page)
                current["page_end"]   = page if current["page_end"]   is None else max(current["page_end"], page)
            if el.get("type") not in current["types"]:
                current["types"].append(el.get("type"))
            current["flags"].extend(el.get("flags", []))

    if current is not None:
        sections.append(close(current))

    return sections


def _subject_from_path(file_path: str, root: str | Path) -> str | None:
    """
    Derive a subject from directory structure: <root>/<subject>/<file>.pdf
    -> "<subject>". Returns None if the file sits directly in `root` with
    no subject subfolder (caller decides how to handle that — see
    default_subject in extract_directory_as_documents).
    """
    try:
        rel = Path(file_path).resolve().relative_to(Path(root).resolve())
    except ValueError:
        return None
    return rel.parts[0] if len(rel.parts) > 1 else None


def extract_directory_as_documents(
    directory: str | Path,
    *,
    default_subject: str = "unassigned",
    pattern: str = "*.pdf",
    recursive: bool = True,
    on_error: Literal["continue", "raise"] = "continue",
    **extractor_kwargs: Any,
) -> Iterator[Document]:
    """
    Walk `directory` (expected layout: <directory>/<subject>/<file>.pdf),
    extract each PDF, group its elements into semantic sections, and yield
    one LangChain Document per section.

    Streams — yields Documents as each file finishes, doesn't hold the
    whole corpus in memory at once.

    Metadata on every returned Document:
        source      — full file path (unique even with same-named files
                       across different subject folders)
        subject     — derived from the immediate parent folder name, or
                       `default_subject` if the PDF sits directly in
                       `directory` with no subject subfolder
        page        — starting page of the section (int) — kept as a
                       single scalar so calculate_chunk_ids-style logic
                       that expects one int works unmodified
        page_end    — ending page of the section (int)
        types       — comma-joined element types present in this section
                       (Chroma metadata must be scalar, not a list)
        has_flags   — bool — True if any element in this section was
                       flagged by numeric verification (mismatch or
                       auto-correction) — cheap pre-filter for review
                       queues without needing to parse flag detail

    `recursive=True` by default (unlike extract_directory's own default)
    since the <directory>/<subject>/<file>.pdf layout requires it.

    All other keyword arguments (verify_numbers, auto_correct_numbers,
    ocr_backend, etc.) are forwarded to PDFExtractor via extract_directory.
    output_mode is always forced to "content" — sectioning needs
    block_type, but nothing else from full mode.
    """
    extractor_kwargs["output_mode"] = "content"

    for result in extract_directory(
        directory, pattern=pattern, recursive=recursive, on_error=on_error,
        **extractor_kwargs,
    ):
        if "error" in result:
            print(result["error"])
            continue  # caller can inspect via extract_directory directly if they need error handling

        file_path = result["file_path"]
        subject   = _subject_from_path(file_path, directory) or default_subject

        for section in group_into_sections(result["elements"]):
            if not section["content"].strip():
                continue

            yield Document(
                page_content=section["content"],
                metadata={
                    "source":    file_path,
                    "subject":   subject,
                    "page":      section["page_start"] or 0,
                    "page_end":  section["page_end"] or 0,
                    "types":     ",".join(section["types"]),
                    "has_flags": bool(section["flags"]),
                },
            )
