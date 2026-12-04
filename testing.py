import base64
import io
import requests
from pdf2image import convert_from_path
import re
from langchain_core.documents import Document
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from get_embedding_function import get_embedding_function
import json, os


# 1. Convert PDF pages to images
root_dir = Path("data")
CHROMA_PATH = "chroma"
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

## Section headings
Wrap ONLY main section headings in @@ on both sides, e.g. @@Introduction@@.
A main section heading is centered on the page and names a broad topic of the page/document — things like "Introduction," "Grading," "Types of Activation Functions."
Do NOT wrap: exercise or example labels ("Example 1," "Example 2"), sub-headings ("Row 1," "Step 3"), figure captions, table titles, or scenario/case titles tied to one specific instance — even if they are bold, large, or centered. Leave these as plain text with no markup.

The sibling test: before wrapping a title, ask "could there plausibly be a sibling slide/page with the same title but one word flipped or swapped?" — e.g. "...shifts to the Right" vs "...shifts to the Left," "Example 1" vs "Example 2," "Case A" vs "Case B." If yes, it is a specific-instance title, not a main heading — do NOT wrap it, no matter how it's formatted on the page.

Exception — chapter/part/unit numbers as page titles: the sibling test does not apply to a chapter, part, unit, or section number that functions as the top-level title of the page itself (e.g., a cover or divider page where nothing broader appears above it). "Chapter 4" existing alongside a "Chapter 5" elsewhere in the document does not disqualify it — on its own page, with nothing above it, it IS the main heading. The sibling test is only for labels that sit below and are subordinate to some other heading or topic already established on that same page (e.g., "Example 1" appearing under "Types of Activation Functions").

Title blocks — number + title together: when a chapter/part/unit number and its title appear together as one title block (e.g., "Chapter 4" directly above or beside "Market Equilibrium," with nothing else on the page), treat them as a single heading and wrap the whole block once — do not wrap the number and the title as two separate @@...@@ headings.

Examples (for calibration only, do not repeat them in your output):
- "Types of Activation Functions" → main heading → @@Types of Activation Functions@@ (nothing else on the page pairs with it)
- "Example 1: ReLU" → instance label → leave unwrapped (implies a sibling "Example 2")
- "When the demand curve shifts to the right" → instance/case title → leave unwrapped (implies a sibling "...to the left")
- "Comparison Table" → table title → leave unwrapped
- A cover page showing "Chapter 4" above "Market Equilibrium," nothing else on the page → ONE heading → @@Chapter 4 — Market Equilibrium@@ (not two separate @@ blocks)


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
The only markup you are allowed to produce is: @@heading@@, [FIGURE: label] ... [/FIGURE], and markdown tables. Do not invent any other tags, brackets, or labels (for example, never write something like [PAGE:9] — page numbers, if visible as printed text on the page, are transcribed as plain text like any other text, not as a bracketed tag).

## Output format
Output only the extracted content, in the order it appears on the page. No introductory sentence, no closing remarks, no markdown code fences wrapping your answer.
"""""
extraction_prompt_qwen_vlm= """""
You are a document-and-diagram extraction engine. You convert one page image into structured plain text. You never chat, explain, or add commentary — your entire response is the extracted content and nothing else: no preamble ("Here is the extracted text:"), no closing remarks, no disclaimers about the image, no markdown code fence wrapping your answer.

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

Exception — chapter/part/unit numbers as page titles: the sibling test does not apply to a chapter, part, unit, or section number that functions as the top-level title of the page itself (e.g., a cover or divider page where nothing broader appears above it). "Chapter 4" existing alongside a "Chapter 5" elsewhere in the document does not disqualify it — on its own page, with nothing above it, it IS the main heading. The sibling test is only for labels that sit below and are subordinate to some other heading or topic already established on that same page (e.g., "Example 1" appearing under "Types of Activation Functions").

Title blocks — number + title together: when a chapter/part/unit number and its title appear together as one title block (e.g., "Chapter 4" directly above or beside "Market Equilibrium," with nothing else on the page), treat them as a single heading and wrap the whole block once — do not wrap the number and the title as two separate @@...@@ headings.

Examples (for calibration only, do not repeat them in your output):
- "Types of Activation Functions" → main heading → @@Types of Activation Functions@@ (nothing else on the page pairs with it)
- "Example 1: ReLU" → instance label → leave unwrapped (implies a sibling "Example 2")
- "When the demand curve shifts to the right" → instance/case title → leave unwrapped (implies a sibling "...to the left")
- "Comparison Table" → table title → leave unwrapped
- A cover page showing "Chapter 4" above "Market Equilibrium," nothing else on the page → ONE heading → @@Chapter 4 — Market Equilibrium@@ (not two separate @@ blocks)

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
The only markup you are allowed to produce is: @@heading@@, [FIGURE: label] ... [/FIGURE], and markdown tables. Do not invent any other tags, brackets, or labels.

## Output format
Output only the extracted content, in the order it appears on the page. No introductory sentence, no closing remarks, no markdown code fences wrapping your answer.
"""""
document = []
PARENT_DIR = "parent_store"
os.makedirs(PARENT_DIR, exist_ok=True)

def normalize_heading(text):
    """Remove common Markdown formatting for comparison purposes."""
    # Remove bold, italic, underline markers
    text = re.sub(r'\*\*|\*|__|_', '', text)
    # Remove leading/trailing whitespace
    return text.strip()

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

def extract_all(path) -> str:
    extarction: str = ""
    images = convert_from_path(path, dpi=200)
    for page_num, image in enumerate(images):
        # 2. Encode image to base64
        buffered = io.BytesIO()
        image.save(buffered, format="PNG")
        img_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')

        # 3. Send to Ollama (works with ANY vision model name)
        response = requests.post('http://localhost:11434/api/generate', json={
            "model": "Qwen3VL-8B-Instruct-Q8_0",  # <-- Your exact custom name
            "prompt": extraction_prompt_qwen_vlm,
            "images": [img_base64],
            "think": False,
            "stream": False,

            "options": {
                "num_ctx": 8192,
                "top_p": 0.1,
                "temperature": 0.0
            },

            "page_num": page_num + 1,
        })

        extarction += f"{response.json()['response']} [PAGE:{page_num + 1}]\n\n"
        print(f"{response.json()['response']} [PAGE:{page_num + 1}]\n\n")
    return extarction

def load_docs():
    for subdir in root_dir.iterdir():
     if subdir.is_dir():
           for file_path in subdir.iterdir():
                if file_path.is_file():
                    result = extract_all(file_path)
                    fixed = fix_broken_enclosures(result)
                    sections = extract_sections(fixed)
                    put_in_Document_format(sections, subdir.name, file_path.name)

def load_docs_debug():
    for subdir in Path("data_test").iterdir():
     if subdir.is_dir():
           for file_path in subdir.iterdir():
                if file_path.is_file():
                    # result = extract_all(file_path)
                    with open(file_path) as file:
                        result = file.read()
                    fixed = fix_broken_enclosures(result)
                    sections = extract_sections(fixed)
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

def main():
        load_docs_debug()
        print("\n\n", "=" * 100, "\n\n")
        print("raw doc",document, "\n\n")
        split = split_documents(document)
        print("split", split, "\n\n")
        add_to_chroma(split)
        return

if __name__ == "__main__":
    main()