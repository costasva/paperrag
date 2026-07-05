"""Stage 1: extracted artifacts -> canonical Document/Block model.

This is the decoupling layer. Everything downstream (chunking, indexing) sees
only Documents and Blocks, never docling/manifest details. Block types are
explicit so later stages can treat tables, figures, and equations differently.

Sources per paper (from the extraction phase):
  - document.md     : structured text -> heading / paragraph / table blocks
  - descriptions.json + manifest.json : figure / equation blocks (VLM text + crop)

Run (inspect one paper's block model):
    uv run -m paperrag.corpus extracted/<paper-stem>
    uv run -m paperrag.corpus extracted/<paper-stem> --dump   # write blocks.jsonl
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

BlockType = str  # "heading" | "paragraph" | "table" | "figure" | "equation"


@dataclass
class Block:
    id: str
    paper_id: str
    type: BlockType
    text: str                       # the searchable content
    section: str | None = None      # nearest heading (context)
    page: int | None = None
    source: str = "document.md"     # provenance: where this block came from
    crop: str | None = None         # figure/equation crop path, if any


@dataclass
class Document:
    paper_id: str
    title: str
    path: str
    blocks: list[Block] = field(default_factory=list)


_SKIP = re.compile(r"^(<!--.*-->|!\[.*\]\(.*\)|\s*)$")  # placeholders / blank
_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_TABLE_ROW = re.compile(r"^\s*\|")

# Front-matter heading names that are never the paper title. Many conference
# papers (e.g. IGTI) emit a boxed "ABSTRACT" as the first heading in reading
# order, with the real title as the next heading — so "first heading wins" grabs
# the wrong text. When picking the title, skip any heading whose name matches.
_NON_TITLE_HEADINGS = {
    "abstract", "nomenclature", "keywords", "key words", "index terms",
    "contents", "table of contents", "notation", "symbols", "conventions",
    "introduction",
    # nomenclature sub-headings (common in IGTI/turbomachinery papers)
    "roman letters", "greek letters", "latin letters", "roman symbols",
    "greek symbols", "roman", "greek", "subscripts", "superscripts",
    "key subscripts", "key superscripts", "abbreviations", "acronyms",
    "operators", "modifiers", "operators and modifiers",
}


def _is_title_heading(heading: str, paper_id: str) -> bool:
    """Whether a heading looks like the paper title (vs. front-matter/section).

    Conference (e.g. IGTI/ASME) papers front-load an abstract box, a running
    header ("Proceedings of ASME Turbo Expo …"), the paper number as a heading
    ("GT2026178988"), and numbered sections before the real title — so we skip
    all of those and take the first surviving heading.
    """
    norm = re.sub(r"[^a-z0-9 ]", "", heading.lower()).strip()
    if not norm or norm in _NON_TITLE_HEADINGS:
        return False
    if norm[0].isdigit():                        # numbered section, "1. INTRODUCTION"
        return False
    if norm.startswith("proceedings of asme"):   # running header
        return False
    if norm.replace(" ", "") == re.sub(r"[^a-z0-9]", "", paper_id.lower()):
        return False                             # the paper-number heading itself
    return True


def _parse_markdown(paper_id: str, md: str, counter: list[int]) -> tuple[str, list[Block]]:
    """Parse document.md into heading/paragraph/table blocks. Returns (title, blocks)."""
    blocks: list[Block] = []
    title = paper_id
    section: str | None = None
    lines = md.splitlines()
    i = 0
    para: list[str] = []

    def flush_para():
        if para:
            text = " ".join(s.strip() for s in para).strip()
            if text:
                counter[0] += 1
                blocks.append(Block(f"{paper_id}#{counter[0]:04d}", paper_id,
                                    "paragraph", text, section))
            para.clear()

    while i < len(lines):
        line = lines[i]
        m = _HEADING.match(line)
        if m:
            flush_para()
            heading = m.group(2).strip()
            if title == paper_id and _is_title_heading(heading, paper_id):
                title = heading            # first non-front-matter heading is the title
            section = heading
            i += 1
            continue
        if _TABLE_ROW.match(line):
            flush_para()
            rows = []
            while i < len(lines) and _TABLE_ROW.match(lines[i]):
                rows.append(lines[i].rstrip())
                i += 1
            counter[0] += 1
            blocks.append(Block(f"{paper_id}#{counter[0]:04d}", paper_id,
                                "table", "\n".join(rows), section))
            continue
        if _SKIP.match(line):
            flush_para()
            i += 1
            continue
        para.append(line)
        i += 1
    flush_para()
    return title, blocks


def _crop_to_page(crop: str) -> int | None:
    m = re.search(r"p(\d+)-", crop)
    return int(m.group(1)) if m else None


def load_document(paper_dir: Path) -> Document:
    paper_dir = Path(paper_dir)
    manifest = json.loads((paper_dir / "manifest.json").read_text(encoding="utf-8"))
    paper_id = manifest["stem"]
    counter = [0]

    md = (paper_dir / "document.md").read_text(encoding="utf-8")
    title, blocks = _parse_markdown(paper_id, md, counter)

    # Attach figure/equation blocks from the VLM descriptions (authoritative
    # searchable text for image content), keyed by page from the crop name.
    desc_path = paper_dir / "descriptions.json"
    descriptions = json.loads(desc_path.read_text(encoding="utf-8")) if desc_path.exists() else {}
    for crop, text in descriptions.items():
        kind = "figure" if "/fig" in crop or crop.startswith("figures/") else "equation"
        counter[0] += 1
        blocks.append(Block(f"{paper_id}#{counter[0]:04d}", paper_id, kind,
                            text, section=None, page=_crop_to_page(crop),
                            source="vlm", crop=crop))

    return Document(paper_id=paper_id, title=title,
                    path=str(paper_dir), blocks=blocks)


def load_corpus(root: Path = Path("extracted")) -> list[Document]:
    dirs = sorted(p.parent for p in Path(root).glob("*/manifest.json"))
    return [load_document(d) for d in dirs]


def _main() -> None:
    import argparse
    from collections import Counter

    parser = argparse.ArgumentParser(description="Build the canonical block model for one paper.")
    parser.add_argument("paper_dir", type=Path)
    parser.add_argument("--dump", action="store_true", help="write blocks.jsonl into the paper dir")
    args = parser.parse_args()

    doc = load_document(args.paper_dir)
    counts = Counter(b.type for b in doc.blocks)
    print(f"Title:  {doc.title}")
    print(f"Paper:  {doc.paper_id}")
    print(f"Blocks: {len(doc.blocks)}  " + "  ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    print("\nFirst blocks:")
    for b in doc.blocks[:6]:
        preview = b.text.replace("\n", " ")[:90]
        sect = f" [{b.section}]" if b.section else ""
        print(f"  {b.type:9} p{b.page or '-'}{sect}: {preview}")

    if args.dump:
        out = args.paper_dir / "blocks.jsonl"
        with out.open("w", encoding="utf-8") as f:
            for b in doc.blocks:
                f.write(json.dumps(asdict(b)) + "\n")
        print(f"\nWrote {out}")


if __name__ == "__main__":
    _main()
