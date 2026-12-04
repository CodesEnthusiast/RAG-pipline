"""
Command-line interface for pdf_extractor
=========================================
Thin CLI wrapper — all extraction logic lives in pdf_extractor.py, which
can be imported and used as a library independently of this file (e.g.
`from pdf_extractor import PDFExtractor, extract_directory`).

This file only handles: argument parsing, single-file vs. directory-batch
dispatch, and writing results to disk or stdout.

╔═══════════════════════════════════════════════════════════════════════════════╗
║  USAGE                                                                        ║
╠═══════════════════════════════════════════════════════════════════════════════╣
║  # Single file                                                                ║
║  python pdf_extractor_cli.py report.pdf output.json                          ║
║  python pdf_extractor_cli.py report.pdf | jq '.elements[]|select(.type=="table")' ║
║  python pdf_extractor_cli.py scan.pdf out.json --dpi 400                     ║
║  python pdf_extractor_cli.py secret.pdf out.json --password hunter2          ║
║  python pdf_extractor_cli.py fast.pdf out.json --no-ocr --no-camelot         ║
║                                                                                ║
║  # Lean output for RAG ingestion — just content + digit-mismatch flags       ║
║  python pdf_extractor_cli.py report.pdf out.json --content-only             ║
║                                                                                ║
║  # A whole directory of PDFs — writes one <name>.json per file into outdir/  ║
║  python pdf_extractor_cli.py ./contracts ./outdir --auto-correct-numbers    ║
║                                                                                ║
║  # Directory, recursive, streamed as newline-delimited JSON to stdout        ║
║  python pdf_extractor_cli.py ./contracts --recursive | jq -c .source        ║
╚═══════════════════════════════════════════════════════════════════════════════╝
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from pdf_extractor import PDFExtractor, extract_directory, log


# ════════════════════════════════════════════════════════════════════════════
#  Argument parsing
# ════════════════════════════════════════════════════════════════════════════

def _build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pdf_extractor_cli",
        description="Universal PDF extractor — structured JSON output for AI agents.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples:
  # Basic extraction to file
  pdf_extractor_cli.py report.pdf output.json

  # Pipe into jq — grab only tables
  pdf_extractor_cli.py report.pdf | jq '.elements[] | select(.type=="table")'

  # Grab all text content in order
  pdf_extractor_cli.py report.pdf | jq '[.elements[] | select(.type=="text") | .content] | join("\\n")'

  # Scanned PDF — bump DPI for better OCR accuracy
  pdf_extractor_cli.py scan.pdf output.json --dpi 400

  # Encrypted PDF
  pdf_extractor_cli.py secret.pdf output.json --password hunter2

  # Fastest mode (no OCR, no camelot)
  pdf_extractor_cli.py large.pdf output.json --no-ocr --no-camelot

  # Mixed pages: auto-detect background rasters and OCR uncovered regions
  pdf_extractor_cli.py mixed.pdf output.json --region-ocr auto

  # Always run region OCR on every page (use for known problematic PDFs)
  pdf_extractor_cli.py tricky.pdf output.json --region-ocr always

  # Multi-language OCR
  pdf_extractor_cli.py multilang.pdf output.json --lang eng+deu

  # Disable numeric cross-validation (on by default) for max speed
  pdf_extractor_cli.py large.pdf output.json --verify-numbers off

  # Lean RAG-ready output: just content + digit-mismatch flags
  pdf_extractor_cli.py report.pdf output.json --content-only

  # Whole directory of PDFs -> one JSON file per PDF in outdir/
  pdf_extractor_cli.py ./contracts ./outdir --auto-correct-numbers

  # Directory, recursively, streamed to stdout as newline-delimited JSON
  pdf_extractor_cli.py ./contracts --recursive | jq -c .source
""",
    )
    p.add_argument("input_path", help="Path to a PDF file, OR a directory of PDFs")
    p.add_argument("output_path", nargs="?", help=(
        "Single-file mode: output JSON file path (omit for stdout).\n"
        "Directory mode: output DIRECTORY — one <name>.json written per "
        "input PDF (omit to stream newline-delimited JSON to stdout instead)."
    ))

    ocr = p.add_argument_group("OCR options")
    ocr.add_argument("--no-ocr",  dest="ocr", action="store_false", default=True,
                     help="Disable Tesseract OCR entirely")
    ocr.add_argument("--lang",    default="eng", metavar="CODE",
                     help="Tesseract language code(s), e.g. 'eng+fra'  (default: eng)")
    ocr.add_argument("--dpi",     type=int, default=300,
                     help="DPI for full-page OCR rendering  (default: 300)")
    ocr.add_argument("--ocr-threshold", type=float, default=0.05, metavar="RATIO",
                     help="Trigger full-page OCR when text coverage < RATIO  (default: 0.05)")
    ocr.add_argument("--region-ocr", dest="region_ocr",
                     choices=["off", "auto", "always"], default="off",
                     help=(
                         "Handle mixed raster+text pages  (default: off)\n"
                         "  off    — disabled, no overhead\n"
                         "  auto   — detect via lightweight image-block size check,\n"
                         "           only OCR pages that look mixed (recommended)\n"
                         "  always — region OCR every page with native text"
                     ))
    ocr.add_argument("--verify-numbers", dest="verify_numbers",
                     choices=["off", "auto", "always"], default="auto",
                     help=(
                         "Cross-check numeric tokens in the text layer against an\n"
                         "independent OCR pass, to catch font/CMap digit corruption\n"
                         "(e.g. '200' silently extracted as '900')  (default: auto)\n"
                         "  off    — disabled, no overhead\n"
                         "  auto   — only check pages whose native text has digits\n"
                         "  always — check every native-text page"
                     ))
    ocr.add_argument("--auto-correct-numbers", dest="auto_correct_numbers",
                     action="store_true",
                     help=(
                         "Rewrite unambiguous single-number mismatches using the OCR\n"
                         "value instead of just flagging them  (default: off — flag only)"
                     ))
    ocr.add_argument("--ocr-backend", dest="ocr_backend",
                     choices=["tesseract", "easyocr"], default="tesseract",
                     help=(
                         "OCR engine to use everywhere OCR happens  (default: tesseract)\n"
                         "  tesseract — fast, no extra download\n"
                         "  easyocr   — more accurate on small/low-contrast print,\n"
                         "              slower, one-time model download on first use.\n"
                         "              Uses PyTorch — has a much heavier memory footprint;\n"
                         "              auto-falls-back to tesseract if available memory\n"
                         "              looks too low to safely load it (see --ocr-backend-force)"
                     ))
    ocr.add_argument("--ocr-backend-force", dest="ocr_backend_force",
                     action="store_true",
                     help=(
                         "Skip the pre-flight memory check and force --ocr-backend easyocr\n"
                         "regardless of detected available memory  (default: off)"
                     ))

    tbl = p.add_argument_group("Table options")
    tbl.add_argument("--no-camelot", dest="camelot", action="store_false", default=True,
                     help="Skip camelot high-precision table pass")

    img = p.add_argument_group("Image options")
    img.add_argument("--no-images", dest="images", action="store_false", default=True,
                     help="Skip embedded image extraction")

    out = p.add_argument_group("Output options")
    out.add_argument("--content-only", dest="output_mode",
                     action="store_const", const="content", default="full",
                     help=(
                         "Output only page content + digit-verification flags — "
                         "skips images, bboxes, confidence scores, and metadata. "
                         "Much smaller, geared for direct RAG/embedding ingestion."
                     ))

    batch = p.add_argument_group("Batch options (used when input_path is a directory)")
    batch.add_argument("--pattern", default="*.pdf", metavar="GLOB",
                       help="Glob pattern for matching files in the directory  (default: *.pdf)")
    batch.add_argument("--recursive", action="store_true",
                       help="Recurse into subdirectories")
    batch.add_argument("--on-error", choices=["continue", "raise"], default="continue",
                       help=(
                           "continue: skip files that fail to extract and keep going "
                           "(default). raise: stop the whole batch on the first failure."
                       ))

    gen = p.add_argument_group("General options")
    gen.add_argument("--password", default=None,
                     help="Decryption password for encrypted PDFs")
    gen.add_argument("--indent",   type=int, default=2,
                     help="JSON indent width (default: 2; use 0 for minified output)")
    gen.add_argument("--quiet", "-q", action="store_true",
                     help="Suppress progress log messages")
    return p


def _extractor_kwargs(args: argparse.Namespace) -> dict:
    """Collect the PDFExtractor kwargs shared by single-file and batch modes."""
    return dict(
        enable_ocr               = args.ocr,
        ocr_lang                 = args.lang,
        use_camelot              = args.camelot,
        extract_images           = args.images,
        image_dpi                = args.dpi,
        full_page_ocr_threshold  = args.ocr_threshold,
        password                 = args.password,
        region_ocr               = args.region_ocr,
        verify_numbers           = args.verify_numbers,
        auto_correct_numbers     = args.auto_correct_numbers,
        output_mode              = args.output_mode,
        ocr_backend              = args.ocr_backend,
        ocr_backend_force        = args.ocr_backend_force,
    )


# ════════════════════════════════════════════════════════════════════════════
#  Single-file mode
# ════════════════════════════════════════════════════════════════════════════

def _run_single(args: argparse.Namespace) -> None:
    extractor = PDFExtractor(args.input_path, **_extractor_kwargs(args))
    result    = extractor.extract()

    indent  = args.indent if args.indent > 0 else None
    payload = json.dumps(result, indent=indent, ensure_ascii=False, default=str)

    if args.output_path:
        Path(args.output_path).write_text(payload, encoding="utf-8")
        count_desc = (
            f"{result['total_elements']} elements across {result['total_pages']} pages"
            if "total_elements" in result
            else f"{len(result.get('elements', []))} elements across {result.get('total_pages', '?')} pages"
        )
        log.info("━━━  Saved → %s  (%s)  ━━━", args.output_path, count_desc)
    else:
        print(payload)


# ════════════════════════════════════════════════════════════════════════════
#  Directory-batch mode
# ════════════════════════════════════════════════════════════════════════════

def _run_batch(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_path) if args.output_path else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    indent = args.indent if args.indent > 0 else None
    succeeded = failed = 0

    for result in extract_directory(
        args.input_path,
        pattern    = args.pattern,
        recursive  = args.recursive,
        on_error   = args.on_error,
        **_extractor_kwargs(args),
    ):
        if "error" in result:
            failed += 1
            log.error("  \u2717 %s: %s", result["source"], result["error"])
            if not out_dir:
                # Still emit the error record so it's visible in the stream —
                # always compact here, one JSON object per line (JSONL).
                print(json.dumps(result, ensure_ascii=False, default=str))
            continue

        succeeded += 1
        if out_dir:
            stem     = Path(result["file_path"]).stem
            out_file = out_dir / f"{stem}.json"
            out_file.write_text(
                json.dumps(result, indent=indent, ensure_ascii=False, default=str),
                encoding="utf-8",
            )
            log.info("  \u2713 %s → %s", result["source"], out_file)
        else:
            # Streaming to stdout: always compact/one-line (JSONL), regardless
            # of --indent, so output stays pipeable to jq -c / jsonlines tools.
            print(json.dumps(result, ensure_ascii=False, default=str))

    log.info(
        "━━━  Batch complete: %d succeeded, %d failed  ━━━", succeeded, failed,
    )


# ════════════════════════════════════════════════════════════════════════════
#  Entry point
# ════════════════════════════════════════════════════════════════════════════

def main() -> None:
    parser = _build_cli()
    args   = parser.parse_args()

    if args.quiet:
        logging.disable(logging.WARNING)

    input_path = Path(args.input_path)
    if not input_path.exists():
        parser.error(f"path not found: {input_path}")

    if input_path.is_dir():
        _run_batch(args)
    else:
        _run_single(args)


if __name__ == "__main__":
    main()
