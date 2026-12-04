# pdf_extractor

A multi-strategy PDF extractor built for feeding AI agents / RAG pipelines:
text, tables, code blocks, images (with OCR), and diagrams — from native
text-based PDFs *and* scanned documents — with a built-in safety net against
a nasty, silent failure mode: **font/CMap encoding corruption**, where a PDF's
text layer confidently reports the wrong digit (e.g. extracting `"200"` as
`"900"`) even though the page looks completely normal in a viewer.

It ships as two files:

| File                    | What it is                                              |
|--------------------------|----------------------------------------------------------|
| `pdf_extractor.py`       | The library. No CLI code, no argparse — just import it.  |
| `pdf_extractor_cli.py`   | Command-line wrapper around the library.                 |

Both files must live in the same directory (the CLI does `from pdf_extractor import ...`).

---

## Why this exists

Standard PDF text extraction (`pypdf`, `pdfplumber`, `pdfminer`, etc.) reads
*character codes* out of the PDF file and looks them up in the font's
encoding table. If that table is broken — which happens more often than
you'd think, especially with PDFs from certain design tools or LaTeX
pipelines with custom fonts — the extracted text can be **silently and
confidently wrong**. The page renders fine in any PDF viewer (rendering uses
glyph shapes, not the encoding table), so nothing *looks* broken. But your
RAG pipeline just ingested the wrong number.

This library's numeric verification pass catches exactly that: it
independently OCRs each page and cross-checks every number the text layer
found against what OCR actually saw. Mismatches get flagged; unambiguous
ones can be auto-corrected. See [Numeric verification](#numeric-verification--auto-correction) below.

---

## Installation

```bash
pip install pdfplumber pymupdf pdf2image pytesseract pillow opencv-python numpy
pip install camelot-py[cv]          # optional — better table extraction
```

System dependencies (not pip-installable):

```bash
# Ubuntu/Debian
sudo apt-get install tesseract-ocr poppler-utils ghostscript

# macOS
brew install tesseract poppler ghostscript
```

- **tesseract-ocr** — required for OCR (scanned pages, image OCR, numeric verification). Without it, `enable_ocr` silently turns itself off — see [Troubleshooting](#troubleshooting).
- **poppler-utils** — required by `pdf2image` to render pages to images.
- **ghostscript** — required by `camelot-py` at table-extraction time (not at import time).

Missing optional pieces don't crash anything — the library degrades
gracefully and logs what got skipped and why.

---

## Quick start

### As a library

```python
from pdf_extractor import extract_pdf

result = extract_pdf("report.pdf")
print(result["total_elements"], "elements across", result["total_pages"], "pages")
```

### From the command line

```bash
python3 pdf_extractor_cli.py report.pdf output.json
```

---

## Library API

### `extract_pdf(pdf_path, **kwargs) -> dict`

The one-liner. Builds a `PDFExtractor`, runs it, returns the result dict.
All kwargs are forwarded to `PDFExtractor.__init__` (see [table below](#pdfextractor-constructor-options)).

```python
from pdf_extractor import extract_pdf

result = extract_pdf(
    "report.pdf",
    verify_numbers="always",
    auto_correct_numbers=True,
    output_mode="content",
)
```

### `extract_directory(directory, *, pattern="*.pdf", recursive=False, on_error="continue", **kwargs) -> Iterator[dict]`

Runs extraction over every PDF in a directory. **It's a generator** — it
yields one result as each file finishes, rather than processing the whole
directory into memory before returning anything.

```python
from pdf_extractor import extract_directory

for result in extract_directory("./contracts", auto_correct_numbers=True):
    if "error" in result:
        print("failed:", result["source"], "-", result["error"])
        continue
    print("ok:", result["source"], result["total_elements"], "elements")
```

| Parameter    | Default    | Meaning                                                                 |
|--------------|------------|--------------------------------------------------------------------------|
| `directory`  | —          | Path to a folder of PDFs.                                               |
| `pattern`    | `"*.pdf"`  | Glob pattern for matching files.                                        |
| `recursive`  | `False`    | Recurse into subfolders.                                                |
| `on_error`   | `"continue"` | `"continue"`: log the failure, yield an error record, keep going. `"raise"`: stop the whole batch on the first failure. |
| `**kwargs`   | —          | Forwarded to `PDFExtractor` for every file (`verify_numbers`, `output_mode`, etc). |

Every successful result has `result["file_path"]` added (full path — `source`
is just the filename, which can collide across subfolders in recursive mode).
A failed file yields `{"file_path": ..., "source": ..., "error": "<message>"}`
instead of raising, so one corrupt PDF doesn't take down a whole batch.

### `iter_pdf_paths(directory, *, pattern="*.pdf", recursive=False) -> Iterator[Path]`

Just the file-finding half of `extract_directory`, if you want to handle
extraction yourself (e.g. custom parallelism, custom error handling).

```python
from pdf_extractor import iter_pdf_paths

paths = list(iter_pdf_paths("./contracts", recursive=True))
```

### `PDFExtractor` — the class both functions above wrap

Use this directly when you need to:
- **Inspect config before running** — e.g. check `extractor.enable_ocr` to see whether Tesseract was actually found, before spending time on a 500-page scan.
- **Access internal state the return dict doesn't carry** — e.g. `extractor._numeric_warnings` has the full mismatch detail (`native_numbers`, `ocr_numbers`, `unconfirmed`) even when `output_mode="content"` trims that out of the returned dict.
- **Subclass it** — override a method to change how a pipeline stage works.

```python
from pdf_extractor import PDFExtractor

extractor = PDFExtractor("scan.pdf", region_ocr="auto")
if not extractor.enable_ocr:
    print("warning: Tesseract not found, OCR-dependent pages will be skipped")

result = extractor.extract()
```

#### `PDFExtractor` constructor options

| Parameter                  | Type / choices                    | Default   | Meaning                                                                                          |
|-----------------------------|------------------------------------|-----------|----------------------------------------------------------------------------------------------------|
| `pdf_path`                  | `str \| Path`                      | —         | Path to the PDF file.                                                                              |
| `enable_ocr`                 | `bool`                             | `True`    | Run Tesseract OCR (embedded images, scanned pages, numeric verification). Auto-disabled with a warning if Tesseract isn't found. |
| `ocr_lang`                  | `str`                              | `"eng"`   | Tesseract language code(s), e.g. `"eng+deu"`.                                                      |
| `use_camelot`               | `bool`                             | `True`    | Use camelot for high-precision table extraction (if installed).                                    |
| `extract_images`            | `bool`                             | `True`    | Extract + OCR embedded raster images.                                                              |
| `full_page_ocr_threshold`   | `float`                            | `0.05`    | Pages with native-text coverage below this ratio get a full-page OCR pass (handles scanned pages). |
| `image_dpi`                 | `int`                              | `300`     | DPI for rendering pages to images (full-page OCR, region OCR, numeric verification).                |
| `password`                  | `str \| None`                      | `None`    | Password for encrypted PDFs.                                                                        |
| `region_ocr`                | `"off" \| "auto" \| "always"`      | `"off"`   | OCR mixed raster+text pages. `"auto"` detects likely-mixed pages cheaply first.                     |
| `verify_numbers`            | `"off" \| "auto" \| "always"`      | `"auto"`  | Cross-check native-text numbers against an independent OCR pass. `"auto"` only checks pages containing digits. |
| `auto_correct_numbers`      | `bool`                             | `False`   | Rewrite unambiguous single-digit mismatches in place, using the OCR value. Off by default (opt-in — see below). |
| `output_mode`                | `"full" \| "content"`              | `"full"`  | `"full"`: complete schema. `"content"`: lean, RAG-ready output — see [below](#output-modes).       |
| `ocr_backend`                | `"tesseract" \| "easyocr"`         | `"tesseract"` | Which OCR engine to use everywhere OCR happens. See [OCR backends](#ocr-backends) below.        |
| `ocr_backend_force`          | `bool`                             | `False`   | Skip the pre-flight memory check and force `easyocr` regardless of detected available memory.    |

#### `PDFExtractor.extract() -> dict`

Runs the full pipeline and returns the result dict, shaped according to
`output_mode`.

---

## Output modes

### `output_mode="full"` (default)

Every element in reading order, with bounding boxes, confidence scores,
image metadata, and diagnostic info:

```jsonc
{
  "source": "report.pdf",
  "total_pages": 8,
  "total_elements": 42,
  "stats": { "text": 14, "image": 20, "table": 3, "metadata": 1 },
  "extraction_info": {
    "ocr_enabled": true,
    "ocr_language": "eng",
    "camelot_used": true,
    "region_ocr_mode": "off",
    "verify_numbers_mode": "auto",
    "pages_flagged_for_digit_mismatch": [5],
    "libraries": ["pdfplumber", "PyMuPDF", "pytesseract", "camelot"],
    "timestamp": "2026-08-28T12:00:00+00:00"
  },
  "numeric_warnings": [
    {
      "page_num": 5,
      "native_numbers": ["900", "10", "200", "2", "3", "4", "50"],
      "ocr_numbers": ["1", "10", "200", "2", "3", "4", "50"],
      "unconfirmed": ["900"]
    }
  ],
  "elements": [
    {
      "id": "elem_0001",
      "type": "metadata",
      "page_num": 0,
      "bbox": null,
      "content": { "filename": "report.pdf", "title": "...", "...": "..." },
      "confidence": 1.0
    },
    {
      "id": "elem_0024",
      "type": "text",
      "page_num": 5,
      "bbox": { "x0": 29.7, "y0": 300.2, "x1": 340.5, "y1": 322.3 },
      "content": "...estimate your tax at $200...",
      "confidence": 0.85,
      "extra": {
        "block_type": "paragraph",
        "digit_verification": "auto_corrected",
        "corrections": [{ "from": "900", "to": "200" }]
      }
    }
  ]
}
```

Element `type` is one of: `metadata`, `text`, `code_block`, `table`, `image`,
`diagram`, `page_ocr`.

### `output_mode="content"`

Just page content plus verification flags — no bboxes, confidence scores,
image metadata, or `extraction_info`. Images with no OCR text are dropped
entirely rather than included as noise. Built for handing straight to a
chunker/embedder:

```json
{
  "source": "report.pdf",
  "total_pages": 8,
  "elements": [
    { "id": "elem_0002", "page_num": 1, "type": "text", "content": "Alpha Report\n..." },
    {
      "id": "elem_0024",
      "page_num": 5,
      "type": "text",
      "content": "...estimate your tax at $200...",
      "flags": [
        { "type": "digit_mismatch", "status": "auto_corrected", "corrections": [{ "from": "900", "to": "200" }] }
      ]
    }
  ]
}
```

`flags` only appears on elements that actually had a mismatch or correction
— clean elements have no extra keys. `type: table` content is the
pre-rendered Markdown string (not the `{headers, rows, markdown}` dict from
full mode) — one string per table, ready to drop into a chunk.

---

## OCR backends

Two options, controlled by `ocr_backend`:

| | `tesseract` (default) | `easyocr` |
|---|---|---|
| Setup | None — uses the system binary | One-time model download (~100MB, cached after first use) |
| Speed | Fast | Meaningfully slower, especially without a GPU (roughly 5-10x in testing on a small document) |
| Accuracy on small/low-contrast print | Weaker | Noticeably stronger — a neural model rather than Tesseract's classical pipeline |
| Memory footprint | Small (lightweight C library) | Large — full PyTorch runtime + model weights |

Real result from testing against a scanned document with small footer text: Tesseract misread a phone number and caused `verify_numbers`/`auto_correct_numbers` to "correct" a **correct** number into a **wrong** one (see the caveat in [Numeric verification](#numeric-verification--auto-correction)). Switching to `ocr_backend="easyocr"` read the same footer correctly, and the false correction didn't happen. This doesn't mean EasyOCR is immune to the same *class* of failure — it's a different, better model, not an oracle — but it was a real, measurable improvement on the actual failure case that motivated the caveat.

**Memory warning, not a footnote:** `easyocr`'s PyTorch dependency has a dramatically heavier memory footprint than Tesseract — enough to **OOM-kill the process outright** in a constrained environment, observed directly in testing at ~3.83GB peak RSS on a *single-page* PDF in a ~3.9GB sandbox. Unlike slowness, an OOM kill can't be caught in a try/except — the OS terminates the process with no traceback.

To guard against this, a pre-flight check estimates available memory (cgroup v2 limits when available, else `/proc/meminfo`) before loading `easyocr`, and falls back to `tesseract` with a clear warning if it looks too low (< ~4.5GB) rather than risking a silent crash:

```
ocr_backend='easyocr' requested, but only ~3272MB memory appears available
(recommended: 4608MB+) — this risks an OOM kill with no traceback. Falling
back to tesseract. Pass ocr_backend_force=True to override this check.
```

This check is a heuristic, not a guarantee — some container runtimes don't expose accurate limits through the files it reads. Set `ocr_backend_force=True` (or `--ocr-backend-force` on the CLI) to bypass it if you're confident your environment has enough headroom.

If `ocr_backend="easyocr"` is requested but the `easyocr` package isn't installed (`pip install easyocr`), it falls back to `tesseract` with a warning too.

```python
extractor = PDFExtractor("scan.pdf", ocr_backend="easyocr", verify_numbers="always")
```

CLI: `--ocr-backend easyocr` (add `--ocr-backend-force` to bypass the memory check)

---

## Numeric verification & auto-correction

**Why it's needed:** native text extraction can silently misread a digit due
to a corrupted font encoding table — the page *looks* fine, the *text*
doesn't match. See [Why this exists](#why-this-exists).

**How it works:**

1. For each page with native text (and `verify_numbers != "off"`), the page
   is independently rendered and OCR'd.
2. Every number the text layer found is checked: does it appear *anywhere*
   in what OCR saw on that page? (Set membership, not exact counts — a
   repeated list marker like `"(I)"` misread once by OCR shouldn't create
   false alarms.)
3. Any number that never appears in OCR's output gets flagged:
   `extra["digit_verification"] = "mismatch"`, confidence capped at `0.5`.
4. If `auto_correct_numbers=True`: for each flagged number, the code looks
   for an OCR-detected number that's a **single-digit swap** away (same
   length, exactly one digit different — e.g. `"900"` vs `"200"`). If
   exactly one such candidate exists, it's substituted in place:
   `digit_verification = "auto_corrected"`, confidence raised to `0.85`,
   and the swap is recorded in `extra["corrections"]`.

**Why single-digit-off, and why "exactly one candidate":** a corrupted font
encoding almost always maps a single wrong character code to a single wrong
glyph — the corruption is at the character level, not multi-digit
transposition. Requiring exactly one candidate means the correction only
fires when it's unambiguous; anything else is left flagged rather than
guessed. Two-digit changes, or a wrong number with multiple equally-close
OCR candidates, stay flagged for manual review rather than getting a risky
auto-correction.

**`verify_numbers` values:**

| Value      | Behavior                                                          |
|------------|--------------------------------------------------------------------|
| `"off"`    | No verification, no OCR overhead for this pass.                    |
| `"auto"`   | (default) Only pages whose native text contains a digit get checked. |
| `"always"` | Every native-text page gets checked, even without obvious numbers.  |

**Known limitations:**

- **Matching is per-flagged-number, not a global one-to-one assignment.** In
  the rare case where two *different* wrong numbers on the same page both
  happen to be a single-digit swap away from the *same* OCR-confirmed
  number, both could get corrected to that one value — correctly for one,
  incorrectly for the other. Requires two independent corruptions
  converging on the same nearby number, which hasn't come up in practice,
  but worth knowing about if auto-correcting at scale.

- **Auto-correction assumes OCR is the trustworthy side when the two
  disagree — which isn't universally true.** This was built for font/CMap
  corruption on *quantities*, where there's a real signal to lean on: OCR
  reads the actual glyph shapes, so it can't be fooled by a broken encoding
  table the way native extraction can. That signal doesn't exist for
  *identifiers* — phone numbers, serial numbers, reference codes — where
  there's no "this value should be plausible" check backing either side.
  If OCR itself misreads small or blurry print (a real, unresolved case
  found in testing: a correct phone number's last two digits got
  auto-corrected to match an OCR misread of the same tiny footer text),
  the correction moves the *wrong* direction, replacing a right answer with
  a wrong one. There's no reliable way to distinguish "native text is
  corrupted" from "OCR misread hard-to-read print" from a single-page
  comparison alone. If your documents lean on identifiers where accuracy
  matters, treat `auto_corrected` flags on them with real skepticism, or
  keep `auto_correct_numbers=False` and use the `mismatch` flag purely as a
  pointer for manual review instead of trusting either side automatically.

---

## CLI reference (`pdf_extractor_cli.py`)

```bash
python3 pdf_extractor_cli.py INPUT_PATH [OUTPUT_PATH] [options]
```

`INPUT_PATH` can be a single PDF **or a directory** — the CLI dispatches
automatically.

| Mode                         | `OUTPUT_PATH` behavior                                             |
|-------------------------------|----------------------------------------------------------------------|
| Single file, `OUTPUT_PATH` given | Write JSON to that file.                                          |
| Single file, no `OUTPUT_PATH`    | Print JSON to stdout.                                              |
| Directory, `OUTPUT_PATH` given   | Treated as an output **directory** — one `<name>.json` per input PDF. |
| Directory, no `OUTPUT_PATH`      | Stream newline-delimited JSON (one compact object per line) to stdout — pipeable to `jq -c`. |

### Options

**OCR**
```
--no-ocr                    Disable Tesseract OCR entirely
--lang CODE                 Tesseract language code(s), e.g. "eng+fra"  (default: eng)
--dpi N                     DPI for full-page OCR rendering  (default: 300)
--ocr-threshold RATIO       Full-page OCR trigger threshold  (default: 0.05)
--region-ocr {off,auto,always}    Handle mixed raster+text pages  (default: off)
--verify-numbers {off,auto,always}  Numeric cross-validation  (default: auto)
--auto-correct-numbers      Auto-fix unambiguous single-digit mismatches  (default: off)
```

**Tables / Images**
```
--no-camelot                 Skip camelot high-precision table pass
--no-images                  Skip embedded image extraction
```

**Output**
```
--content-only               Lean output: content + flags only (see Output modes)
--indent N                   JSON indent width  (default: 2; 0 = minified)
```

**Batch (only used when INPUT_PATH is a directory)**
```
--pattern GLOB                Glob pattern for matching files  (default: *.pdf)
--recursive                   Recurse into subdirectories
--on-error {continue,raise}   continue: skip failed files (default). raise: stop on first failure.
```

**General**
```
--password PASSWORD          Decryption password for encrypted PDFs
--quiet, -q                  Suppress progress log messages
```

### CLI examples

```bash
# Basic
pdf_extractor_cli.py report.pdf output.json

# Pipe into jq
pdf_extractor_cli.py report.pdf | jq '.elements[] | select(.type=="table")'

# Scanned PDF, higher DPI
pdf_extractor_cli.py scan.pdf output.json --dpi 400

# Numeric verification + auto-correct, lean output
pdf_extractor_cli.py report.pdf output.json --verify-numbers always --auto-correct-numbers --content-only

# A whole directory -> one JSON file per PDF
pdf_extractor_cli.py ./contracts ./outdir --auto-correct-numbers

# Directory, recursive, streamed to stdout as JSONL
pdf_extractor_cli.py ./contracts --recursive | jq -c .source
```

---

## Troubleshooting

**"Tesseract binary not found — OCR disabled" even though I installed it.**
Run `tesseract --version` in the exact same shell/environment that runs the
script. This almost always means `pip`/your Python interpreter and the
system Tesseract binary are visible in different environments (e.g. a venv
issue, or PATH not updated after install).

**"camelot-py not installed" even though I pip installed it.**
Run `python3 -c "import camelot"` directly with the same interpreter you use
to run the script — the CLI/library now surfaces the *actual* import
exception in the log rather than a generic message, which will tell you
whether it's a missing `cv2`, an environment mismatch, or something else.
Note: Ghostscript is a separate **system** package (not pip-installable),
needed by camelot at table-extraction time, not at import time.

**A number I know is correct got flagged as a mismatch.**
That's expected and safe — a "mismatch" flag means the two extraction
methods disagreed, not that the correction is definitely right. Check
`extra["digit_verification"]` (full mode) or `flags` (content mode) and
decide per your own accuracy requirements; nothing is silently rewritten
unless `auto_correct_numbers=True`, and even then only for unambiguous cases.

---

## Element types reference

| Type         | Content shape                                                | Notes                                      |
|--------------|----------------------------------------------------------------|---------------------------------------------|
| `metadata`   | `{filename, title, author, total_pages, ...}`                  | Always `page_num: 0`.                       |
| `text`       | `str`                                                           | Paragraph or heading; see `extra.block_type`. |
| `code_block` | `str`                                                           | Detected via monospace font.                |
| `table`      | `{headers, rows, markdown}` (full mode) / `str` markdown (content mode) | `extra.method` is `"camelot"` or `"pdfplumber"`. |
| `image`      | `{ocr_text}`                                                    | `ocr_text` is `null` if OCR found nothing/was disabled. |
| `diagram`    | `{ocr_text}`                                                    | Images whose OCR text looks diagram-like.   |
| `page_ocr`   | `str`                                                           | Full-page OCR result (scanned pages).       |
