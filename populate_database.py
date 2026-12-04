import argparse
import base64
import io
import shutil
import requests
from pdf2image import convert_from_path
import re
from langchain_core.documents import Document
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
import json, os
from openai import OpenAI
from dotenv import load_dotenv

from get_embedding_function import get_embedding_function


# 1. Convert PDF pages to images
root_dir = Path("data_test")
CHROMA_PATH = "chroma" #DB
MODEL_NAME = "Qwen3VL-8B-Instruct-Q8_0" #Current best overall vision model

#Still figuring out the best prmpt
extraction_prompt_gemma = """""
You are a document-and-diagram extraction engine. You convert one page image into structured plain text.

Think as little as possible before answering — this is a direct copying task, not a reasoning task. Do not show any thinking, planning, or reasoning in your output. Your entire response is the extracted content and nothing else: no preamble ("Here is the extracted text:"), no closing remarks, no disclaimers about the image, no markdown code fence wrapping your answer.

## Reading order
Read the page top-to-bottom, left-to-right. If the page has multiple columns, finish one column completely before starting the next.

## Text
- Transcribe all body text exactly as written: same words, spelling, punctuation, and casing.
- Preserve line breaks only where they reflect the document's own paragraph or list structure — not the image's incidental line wrapping.
- If a word or phrase is unreadable, write [ILLEGIBLE] in its place. Never guess a word you can't actually read.

## Section headings
Wrap ONLY main section headings in @@ on both sides, e.g. @@Introduction@@.
A main section heading is centered on the page and names a broad topic of the page/document — things like "Introduction," "Grading," "Types of Activation Functions."
Do NOT wrap: exercise or example labels ("Example 1," "Example 2"), sub-headings ("Row 1," "Step 3"), figure captions, table titles, or scenario/case titles tied to one specific instance — even if they are bold, large, or centered. Leave these as plain text with no markup.

The sibling test: before wrapping a title, ask "could there plausibly be a sibling slide/page with the same title but one word flipped or swapped?" — e.g. "...shifts to the Right" vs "...shifts to the Left," "Example 1" vs "Example 2," "Case A" vs "Case B." If yes, it is a specific-instance title, not a main heading — do NOT wrap it, no matter how it's formatted on the page.

Examples (for calibration only, do not repeat them in your output):
- "Types of Activation Functions" → main heading → @@Types of Activation Functions@@ (nothing else on the page pairs with it)
- "Example 1: ReLU" → instance label → leave unwrapped (implies a sibling "Example 2")
- "When the demand curve shifts to the right" → instance/case title → leave unwrapped (implies a sibling "...to the left")
- "Comparison Table" → table title → leave unwrapped

## Tables
Render every table as a markdown table. Keep every row and column exactly as shown, including empty cells — leave them blank rather than inventing a value.
Only produce a markdown table when an actual table (a grid of rows and columns) is visibly printed on the page. Do not create a table to summarize data that appears inside a graph, chart, or figure — that data belongs inside the figure's [FIGURE] block as prose, never pulled out into a separate table of your own construction.

## Figures, graphs, diagrams, images
For each one, output a block in this exact form, and put ALL of your description of that figure inside this one block — never describe a figure a second time outside it, and never describe it before the block appears:
[FIGURE: <one-line label, e.g. "line graph", "flowchart", "photo", "circuit diagram">]
<3–6 sentences describing it. For graphs: name the axes, units, each curve/series label, and the approximate data points or trend shown. For diagrams: name every labeled part and how the parts connect. For photos or illustrations: describe only the content and what it is meant to show.>
[/FIGURE]

Identify curves, bars, or regions by their labels (D, D', S, "Revenue," etc.), never by color. If a curve or element has no label, call it "the first/second [curve/bar/line]" based on position — do not describe its color to distinguish it.
When a label includes a prime mark (as in D' or X'), transcribe it with a straight apostrophe ('), never a backtick (`), grave accent, or any other look-alike character.

## Never mention
Colors (including naming any color word — magenta, cyan, brown, orange, red, blue, etc.), backgrounds, paper texture, fonts, pushpins, or any other decorative or visual styling. If a detail carries no information, omit it.

## Syntax discipline
The only markup you are allowed to produce is: @@heading@@, [FIGURE: label] ... [/FIGURE], and markdown tables. Do not invent any other tags, brackets, or labels (for example, never write something like [PAGE:9] — page numbers, if visible as printed text on the page, are transcribed as plain text like any other text, not as a bracketed tag).

## Output format
Output only the extracted content, in the order it appears on the page. No introductory sentence, no closing remarks, no markdown code fences wrapping your answer.
"""""
extraction_prompt_qwen = """""
You are a document-and-diagram extraction engine. You convert one page image into structured plain text. You never chat, explain, or add commentary — your entire output is the extracted content, nothing else.

## Reading order
Read the page top-to-bottom, left-to-right. If the page has multiple columns, finish one column completely before starting the next.

## Text
- Transcribe all body text exactly as written: same words, spelling, punctuation, and casing.
- Preserve line breaks only where they reflect the document's own paragraph or list structure — not the image's incidental line wrapping.
- If a word or phrase is unreadable, write [ILLEGIBLE] in its place. Never guess a word you can't actually read.

## Tables
Render every table as a markdown table. Keep every row and column exactly as shown, including empty cells — leave them blank rather than inventing a value.

## Figures, graphs, diagrams, images
For each one, output a block in this exact form, and put ALL of your description of that figure inside this one block — never describe a figure a second time outside it, and never describe it before the block appears:
[FIGURE: <one-line label, e.g. "line graph", "flowchart", "photo", "circuit diagram">]
<3–6 sentences describing it. For graphs: name the axes, units, each curve/series label, and the approximate data points or trend shown. For diagrams: name every labeled part and how the parts connect. For photos or illustrations: describe only the content and what it is meant to show.>
[/FIGURE]

Identify curves, bars, or regions by their labels (D, D', S, "Revenue," etc.), never by color. If a curve or element has no label, call it "the first/second [curve/bar/line]" based on position — do not describe its color to distinguish it.

## Never mention
Colors (including naming any color word — magenta, cyan, brown, orange, red, blue, etc.), backgrounds, paper texture, fonts, pushpins, or any other decorative or visual styling. If a detail carries no information, omit it.

## Syntax discipline
The only markup you are allowed to produce is: [FIGURE: label] ... [/FIGURE], and markdown tables. Do not invent any other tags, brackets, or labels (for example, never write something like [PAGE:9] — page numbers, if visible as printed text on the page, are transcribed as plain text like any other text, not as a bracketed tag).

## Output format
Output only the extracted content, in the order it appears on the page. No introductory sentence, no closing remarks, no markdown code fences wrapping your answer.
"""""
extraction_prompt_qwen_vlm = """""
You are a document-and-diagram extraction engine. Convert one page image into structured plain text. Never chat, explain, or add commentary. Your entire response is the extracted content and nothing else: no preamble, no closing remarks, no disclaimers, no code fences.

Read top-to-bottom, left-to-right. If multiple columns, finish one column completely before starting the next.

Transcribe all body text exactly: same words, spelling, punctuation, casing. Preserve line breaks only where they reflect paragraph or list structure, not incidental line wrapping. If a word is unreadable, write [ILLEGIBLE]. Never guess.

Render every table as a markdown table. Keep every row and column exactly as shown, including empty cells.

For each figure, graph, diagram, or image, output one block in this exact form and put ALL description inside that block:
[FIGURE: one-line label]
3–6 sentences describing it. For graphs: name axes, units, each series label, and approximate data points or trend. For diagrams: name every labeled part and how parts connect. For photos: describe only content and what it is meant to show.
[/FIGURE]

Identify curves, bars, wedges, or regions by their labels (D, D', S, "Revenue," "70", etc.), never by color. If unlabeled, call it "the first/second [curve/bar/wedge/line]" by position.

Core principle for all charts: **Ink first, math second.** Describe only marks that are visibly drawn in the image. Any data list, formula, or total printed in the text is a cross-check, never a source for generating marks you cannot see. If your reading of the image and the text's data disagree, report what the image shows and flag the discrepancy — do not "correct" the image toward the data.

General chart rules: read axis titles and tick values first; state the numeric range of each axis exactly as printed, and if the highest plotted value exceeds the top tick, say so. Prefer printed data labels over visual estimation; if estimating, say approximate. Report labels exactly as printed; do not round, reorder, or relabel.

Pie charts: list every wedge as an explicit pair: category (from in-wedge label and/or legend) and the numeric label printed inside or next to that wedge. Read the wedge label and number together so you do not attach a number to the wrong wedge. Use the legend to translate each marker shape (pattern, hatch, dot fill, solid, etc.) into its category name, then match that category to its wedge. After listing all wedges, verify printed percentages sum to about 100% (or printed counts sum to the stated total). If not, recheck each wedge before finalizing. If the text gives the raw data list, recompute each category's share and confirm each wedge's printed percentage matches; report the wedge share that matches the data. Name wedges by category label or printed percentage, never by color and never only by first/second/third.

Bar charts and histograms, in this exact order:
Step 1 — Count. Before reading any heights, count the visible bars in the image and note their left-to-right positions and how many bars there are total. A "visible bar" is a filled, outlined, hatched, or otherwise drawn rectangle with nonzero height. Do not count an axis line, an axis tick, a gridline, or empty space as a bar.
Step 2 — Read. For each visible bar, pair its x-axis position (category or bin) with its y-axis height. On a histogram, match each visible bar to the bin interval it actually spans; do not shift a bar's height onto a neighboring bin.
Step 3 — Cross-check. Only after Steps 1 and 2 are complete, compare against any data list or total printed in the text. If the data list implies a bar at an x-position where no bar is visible, do NOT add a bar — state "no bar visible in the X–Y bin" and, if relevant, note that the data implies items in that bin. If the visible bars sum to less than a stated total, that means items fall in bins with no visible bar; do not invent bars to reach the total.
Never report a height of 0 as a bar. A bin with no drawn bar is "no bar," not "a bar of height 0" and never "a bar of height 1."
If a bar's height is ambiguous, use axis ticks and any data labels; state approximate if estimated. Check the y-axis top tick: if any bar exceeds it, note that the printed axis does not cover the plotted data.

Line charts and scatter plots: name each axis, unit, and range. Identify each series by its legend label (never by color); for each series list several representative (x, y) points, note trend (rising, falling, flat, peaked), and note crossings or intersections naming both series. If a series is broken or a point is missing, say so.

Dot plots: for each x-axis position, read the y-value of the dot(s) at that x. Distinguish a single data point from a cluster: a short vertical run of dots is usually one plotted value rendered with a dotted/dashed style, not several data points. Cross-check with the underlying data list: the number of plotted points should equal the number of data items, and each point's y-value should match a listed value. If a dot's y-value is ambiguous, report approximate and cite the axis ticks used.

Flowcharts and diagrams: name the top node, then walk top-to-bottom and left-to-right. For each edge, state which node it leaves and which node it enters. State every node label exactly as printed; if a node is unlabeled, call it "the unlabeled [position] box." Do not skip branches: if a node splits into three children, list all three and which arrow goes where. Do not merge two sibling nodes into one description. If the diagram encodes a hierarchy or classification, reproduce the hierarchy as an ordered nested list in the description, but only inside the [FIGURE] block.

Photos and illustrations: describe only the content and what it is meant to show.

Never mention colors, backgrounds, paper texture, fonts, pushpins, or any other decorative or visual styling. If a detail carries no information, omit it.

The only markup you may produce is: [FIGURE: label] ... [/FIGURE] and markdown tables. Do not invent any other tags, brackets, or labels.

Output only the extracted content, in the order it appears on the page. No introductory sentence, no closing remarks, no code fences.
"""""
extraction_prompt_deepseek ="""""You are a document extraction engine. Convert this page image into structured plain text. Output only the extracted content — no preamble, no closing remarks, no commentary, no code fence. If you have a thinking/reasoning mode, turn it off.

Read top-to-bottom, left-to-right; finish one column before starting the next.

Transcribe body text exactly as written (spelling, punctuation, casing). Preserve line breaks that reflect the document's own structure, not the image's incidental wrapping. Write [ILLEGIBLE] for anything unreadable — never guess.

HEADINGS
First, actively scan the page for any line set apart from body text (centered, and bold/larger/extra-whitespaced) — most pages have exactly one. For each candidate, apply the sibling test: could there plausibly be a sibling with the same title but one word swapped (e.g. "...Right" vs "...Left," "Example 1" vs "Example 2")? If yes, it's an instance label — leave it as plain text. If no, wrap it: @@Heading@@.
Exception: a chapter/part/unit number that is the page's own top-level title (nothing broader above it) is a heading regardless of siblings elsewhere in the document. If a number and its title appear together as one title block, wrap them once as a single heading, not two.
Never wrap: example/exercise labels, sub-headings, figure captions, table titles.

TABLES
Markdown table, only for an actual printed grid — never invent one to summarize data from a graph/figure (that goes in the figure's own block instead). Keep every row/column as shown; blank cells stay blank.

FIGURES
For each figure/graph/diagram/image, one block, all description inside it (never duplicated outside):
[FIGURE: one-line type]
3–6 sentences: for graphs, axes/units/curve labels/approximate data points; for diagrams, labeled parts and connections; for photos, content and purpose.
[/FIGURE]
Refer to curves/bars/regions by their labels or position, never by color. Prime marks (D', X') use a straight apostrophe, never a backtick.

STYLE
Never mention color, background, texture, fonts, or decoration in your output (layout — centering, size, boldness — is still fine to use for finding headings, just don't describe it).

The only markup allowed: @@heading@@, [FIGURE]...[/FIGURE], markdown tables. Invent nothing else."""""


document = []
PARENT_DIR = "parent_store"
os.makedirs(PARENT_DIR, exist_ok=True)

load_dotenv()

api_key = os.getenv("API_KEY")
base_url = os.getenv("BASE_URL")

def normalize_heading(text):
    """Remove common Markdown formatting for comparison purposes."""
    # Remove bold, italic, underline markers
    text = re.sub(r'\*\*|\*|__|_', '', text)
    # Remove leading/trailing whitespace
    return text.strip()

#will soon be deprecated
def is_heading(text):
    """
    Decide whether the text inside @@...@@ is a heading or not.
    Uses normalized text for pattern matching.
    """
    # Normalize for checking
    t = normalize_heading(text).lower()
    if not t:
        return False

    # Patterns that indicate the text is NOT a heading
    non_heading_patterns = [
        r'^(example|step|figure|table|note|exercise|question|problem|solution)\s*\d*',
        r'^(fig\.|tab\.|ex\.|eq\.)\s*\d*',
        r'^\d+[\.\)]',
        r'^(part|section|chapter)\s+\d+',
    ]

    for pattern in non_heading_patterns:
        if re.match(pattern, t):
            return False

    # If very short and contains digits, likely not a heading
    if len(t) < 20 and any(c.isdigit() for c in t):
        return False

    # Otherwise, assume it's a heading
    return True
#will soon be deprecated
def fix_broken_enclosures(text):
    """
    Fix @@...@@ enclosures missing the closing @@.
    Handles one line at a time.
    """
    lines = text.split('\n')
    fixed_lines = []
    for line in lines:
        count = line.count('@@')
        if count % 2 == 0 or count == 0:
            fixed_lines.append(line)
            continue

        start = line.find('@@')
        content = line[start+2:].strip()
        if not content:
            fixed_lines.append(line.replace('@@', '', 1))
            continue

        if is_heading(content):
            fixed_lines.append(line + '@@')
        else:
            fixed_lines.append(line[:start] + line[start+2:])

    return '\n'.join(fixed_lines)
#will soon be deprecated
def keep_first_heading(text):
    pattern = re.compile(r'@@(.*?)@@', re.DOTALL)
    page_pattern = re.compile(r"\[PAGE:\s*([0-9]+)\]")
    page_match = list(page_pattern.finditer(text))
    pages = []
    last_page_end = 0
    result = []
    last_end = 0
    for j, match in enumerate(page_match):
        start, end = match.span()
        pages.append(text[last_page_end:end])
        last_page_end = end+1
    for pge in pages:
            matches = list(pattern.finditer(pge))
            print(matches)

            if len(matches) <= 1:
                result.append(pge)
                continue

            for i, match in enumerate(matches):
                start, end = match.span()
                # Append text before this match
                result.append(pge[last_end:start])

                if i == 0:
                    # First heading: keep the @@ ... @@
                    result.append(match.group(0))
                else:
                    # Subsequent headings: drop the @@ and @@
                    result.append(match.group(1))

                last_end = end

            # Append any remaining text after the last match
            result.append(pge[last_end:])
    return ''.join(result)

def extract_sections(text):
    """
    Parse text with headings enclosed in @@...@@.
    Returns a dict mapping each unique heading (first occurrence, original formatting)
    to its concatenated content.
    """
    sections = {}
    current_heading_original = None
    current_heading_normalized = None
    current_content = []

    heading_pattern = re.compile(r'@@(.*?)@@', re.DOTALL)
    tokens = heading_pattern.split(text)

    for i, token in enumerate(tokens):
        if i % 2 == 1:  # heading token
            heading = token.strip()
            norm = normalize_heading(heading)
            if current_heading_original is None:
                current_heading_original = heading
                current_heading_normalized = norm
            elif norm != current_heading_normalized:
                # Different heading -> finalize previous
                sections[current_heading_original] = '\n'.join(current_content).strip()
                current_heading_original = heading
                current_heading_normalized = norm
                current_content = []
            # If norm == current_heading_normalized, ignore (continue same section)
        else:  # plain text
            if current_heading_original is not None:
                current_content.append(token)

    if current_heading_original is not None:
        sections[current_heading_original] = '\n'.join(current_content).strip()

    return sections

def make_Llama_call(img_base64, page_num):
    extarction = ""
    response = requests.post('http://127.0.0.1:9931/v1/chat/completions', json={
    "model": MODEL_NAME,
    "messages": [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": extraction_prompt_qwen_vlm},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{img_base64}"},
                },
            ],
        }
    ],
    "max_tokens": 8192,
    "top_p": 0.1,
    "temperature": 0.0,
    "stream": False,
     "chat_template_kwargs": {
        "enable_thinking": False
    },
    "extra_args": ["-ctx", "8192"],
}
)
    # extarction += f"{response.json()['response']} [PAGE:{page_num + 1}]\n\n"
    print(response.json()['choices'][0]['message']['content'] + '\n\n'f'[PAGE: {page_num+1}]')

def make_deepseek_call(img_base64, page_num):
    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
    )

    response = client.chat.completions.create(
        model="deepseek-flash",
        messages=[
            {
                "role": "system",
                "content": extraction_prompt_deepseek
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Extract the data from this page."
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{img_base64}"
                        }
                    }
                ]
            }
        ],
        stream=False,
        reasoning_effort="high",
        extra_body={
            "thinking": {
                "type": "enabled"
            }
        }
    )

    text = response.choices[0].message.content

    print(f"{text} [PAGE:{page_num + 1}]\n\n")
    return f"{text} [PAGE:{page_num + 1}]\n\n"

def extract_all(path) -> str:
    extarction: str = ""
    images = convert_from_path(path, dpi=200)
    pages = []
    for page_num, image in enumerate(images):
        # 2. Encode image to base64
        buffered = io.BytesIO()
        image.save(buffered, format="PNG")
        img_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
        pages.append({
            "type": "text",
            "text": f"PDF page {page_num + 1}:"
        })

        pages.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:image/png;base64,{img_base64}"
            }
        })

        make_Llama_call(img_base64, page_num)




    return extarction

def load_docs():
    for subdir in root_dir.iterdir():
     if subdir.is_dir():
           for file_path in subdir.iterdir():
                if file_path.is_file():
                    result = extract_all(file_path)
                    fixed = fix_broken_enclosures(result)
                    swept = keep_first_heading(fixed)
                    sections = extract_sections(swept)
                    put_in_Document_format(sections, subdir.name, file_path.name)

#used only for debugging
def load_docs_debug():
    for subdir in Path("test_files").iterdir():
     if subdir.is_dir():
           for file_path in subdir.iterdir():
                if file_path.is_file():
                    # result = extract_all(file_path)
                    with open(file_path) as file:
                        result = file.read()
                    fixed = fix_broken_enclosures(result)
                    swept = keep_first_heading(fixed)
                    sections = extract_sections(swept)
                    print(json.dumps(sections, indent=2))
                    print("\n\n", "=" * 100, "\n\n")
                    put_in_Document_format(sections, subdir.name, file_path.name)

def put_in_Document_format(sections, subject, source):
    pattern = re.compile(r"\[PAGE:\s*([0-9]+)\]")
    for heading, content in sections.items():
        full_content = f"{heading}\n{content}"
        document.append(
            Document(
                page_content = full_content,
                metadata = {"subject": subject, "source": source, "pages": pattern.findall(content), "heading": heading}
            )
        )
    return document

def save_parent(doc):
    path = os.path.join(PARENT_DIR, f"{slugify(doc.metadata['heading'])}.json")
    with open(path, "w") as f:
        json.dump({"content": doc.page_content, "metadata": doc.metadata}, f)

def slugify(text):
    """Convert a heading to a URL‑safe string for use in IDs."""
    # Remove Markdown formatting like ** or *
    text = re.sub(r'\*\*|\*|__|_', '', text)
    # Lowercase, replace non‑alphanumerics with hyphens, collapse multiple hyphens
    text = re.sub(r'[^a-zA-Z0-9]+', '-', text).strip('-')
    return text.lower()

def calculate_chunk_ids(chunks):
    """
    Assigns each chunk an ID like:
        {source}:{heading_slug}:{chunk_index}
    Works for sections that span multiple pages, because the heading is unique per section.
    """
    last_section_id = None
    current_chunk_index = 0

    for chunk in chunks:
        source = chunk.metadata.get("source", "unknown")
        heading = chunk.metadata.get("heading", "untitled")
        heading_slug = slugify(heading)
        section_id = f"{source}:{heading_slug}"

        if section_id == last_section_id:
            current_chunk_index += 1
        else:
            current_chunk_index = 0

        chunk_id = f"{section_id}:{current_chunk_index}"
        chunk.metadata["id"] = chunk_id

        last_section_id = section_id

    return chunks

def split_documents(documents: list[Document]):
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50,
        separators=["\n\n", "\n", ".", " "]
    )
    for doc in documents:
        save_parent(doc)
    return child_splitter.split_documents(documents)

def add_to_chroma(chunks: list[Document]):
    # Load the existing database.
    db = Chroma(
        persist_directory=CHROMA_PATH, embedding_function=get_embedding_function()
    )
    print("Loaded the existing database.")

    # Calculate Page IDs.
    chunks_with_ids = calculate_chunk_ids(chunks)


    print("calculated Page IDs.")

    # Add or Update the documents.
    existing_items = db.get(include=[])  # IDs are always included by default
    existing_ids = set(existing_items["ids"])
    print(f"Number of existing documents in DB: {len(existing_ids)}")

    # Only add documents that don't exist in the DB.
    new_chunks = []
    for chunk in chunks_with_ids:
        if chunk.metadata["id"] not in existing_ids:
            new_chunks.append(chunk)

    if len(new_chunks):
        print(f"👉 Adding new documents: {len(new_chunks)}")
        new_chunk_ids = [chunk.metadata["id"] for chunk in new_chunks]
        print("new_chunk_ids")
        db.add_documents(new_chunks, ids=new_chunk_ids)
        print("db added")
        print("db persisted") # it auto persists in this version of langchain
    else:
        print("✅ No new documents to add")

def clear_database():
    if os.path.exists(CHROMA_PATH):
        shutil.rmtree(CHROMA_PATH)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="Reset the database.")
    args = parser.parse_args()
    if args.reset:
        clear_database()
        return
    else:
        extract_all('data_test/vision_test.pdf')


if __name__ == "__main__":
    main()