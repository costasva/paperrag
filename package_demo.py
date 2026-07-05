"""Package a collection's website + Streamlit-front-end data into one zip.

For moving a demo to another machine: you clone the code from GitHub there, unzip
this archive at the repo root, and everything drops into place under collections/.

What goes in (per collection), keeping repo-relative paths:
  - site/                         the built static website
  - summary.md, summary_index.json  (site source)
  - extracted/<stem>/document.md, manifest.json, descriptions.json
                                  the content the retriever loads
  - extracted/<stem>/figures/, equations/
                                  the crop images the front-end shows
  - runs/_embed/                  cached embeddings, so the app doesn't re-embed
                                  the corpus at startup

What is deliberately left OUT (not needed to demo; large):
  - papers/                       original PDFs (~big)
  - extracted/<stem>/pages/       full-page renders (~big; only crops are shown)
  - extracted/<stem>/text/        per-page text (unused at runtime)
  - runs/<hash>/, runs/_chunks/, eval/   evaluation artifacts

Run:
    uv run package_demo.py                 # all collections
    uv run package_demo.py -c IGTI         # one collection (repeatable)
    uv run package_demo.py -c IGTI -o /tmp/igti-demo.zip
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

from paperrag.collection import Collection, list_collections, resolve

# Per-paper files the retriever actually needs (excludes pages/ and text/).
_PAPER_FILES = ("document.md", "manifest.json", "descriptions.json")
_PAPER_DIRS = ("figures", "equations")


def _collection_files(coll: Collection) -> list[Path]:
    files: list[Path] = []

    # Extracted content: curated per-paper files + crop images only.
    if coll.extracted.is_dir():
        for pdir in sorted(p.parent for p in coll.extracted.glob("*/manifest.json")):
            for name in _PAPER_FILES:
                f = pdir / name
                if f.exists():
                    files.append(f)
            for sub in _PAPER_DIRS:
                d = pdir / sub
                if d.is_dir():
                    files += [p for p in sorted(d.rglob("*")) if p.is_file()]

    # Cached embeddings (content-addressed) so the app skips re-embedding at startup.
    embed = coll.runs / "_embed"
    if embed.is_dir():
        files += [p for p in sorted(embed.rglob("*")) if p.is_file()]

    # Website + its summary sources.
    if (coll.base / "site").is_dir():
        files += [p for p in sorted((coll.base / "site").rglob("*")) if p.is_file()]
    for name in ("summary.md", "summary_index.json"):
        f = coll.base / name
        if f.exists():
            files.append(f)

    return files


def _human(n: int) -> str:
    x = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if x < 1024 or unit == "GB":
            return f"{x:.1f}{unit}"
        x /= 1024
    return f"{x:.1f}GB"


def main() -> None:
    parser = argparse.ArgumentParser(description="Zip a collection's site + front-end data.")
    parser.add_argument("-c", "--collection", action="append", default=None,
                        help="collection to include (repeatable; default: all)")
    parser.add_argument("-o", "--out", type=Path, default=None,
                        help="output zip path (default: paper-rag-demo[-<name>].zip)")
    args = parser.parse_args()

    names = args.collection or list_collections()
    if not names:
        sys.exit("No collections found under collections/.")

    out = args.out or Path(
        f"paper-rag-demo{'-' + names[0] if len(names) == 1 else ''}.zip")

    files: list[Path] = []
    for name in names:
        coll = resolve(name)
        if not coll.extracted.is_dir():
            print(f"warning: collection {name!r} has no extracted data, skipping")
            continue
        cfiles = _collection_files(coll)
        size = sum(f.stat().st_size for f in cfiles)
        print(f"  {name}: {len(cfiles)} files, {_human(size)}")
        files += cfiles

    if not files:
        sys.exit("Nothing to package.")

    total = sum(f.stat().st_size for f in files)
    print(f"\nWriting {len(files)} files ({_human(total)} uncompressed) -> {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, arcname=str(f))  # repo-relative path preserved

    print(f"Done: {out}  ({_human(out.stat().st_size)} compressed)")
    print("\nOn the target machine (after cloning the repo from GitHub):")
    print(f"  1. unzip {out.name} -d <repo-root>        # drops files under collections/")
    print("  2. open the site:   collections/<name>/site/index.html")
    print("  3. run the app:     uv run streamlit run app.py")
    print("     (needs a .env with OPENAI_API_KEY for query embedding + "
          "ANTHROPIC_API_KEY for the Answer page)")


if __name__ == "__main__":
    main()
