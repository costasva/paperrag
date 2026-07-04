"""Run extract_paper.py across every PDF in a collection, skipping done ones.

A paper is "done" when its extracted folder has a manifest.json. Papers already
extracted are skipped (unless --force). One docling converter is built and reused
across all papers — docling's model init is expensive, so per-paper subprocesses
would be far slower. A paper that fails is logged and the batch continues.

Run:
    uv run extract_all.py                 # active/default collection
    uv run extract_all.py -c IGTI         # a specific collection
    uv run extract_all.py -c IGTI --force # re-extract even if already done
"""

import argparse
import sys
from pathlib import Path

from paperrag.collection import resolve


def is_done(extracted_root: Path, stem: str) -> bool:
    return (extracted_root / stem / "manifest.json").exists()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch-extract every PDF in a collection (skipping done ones).")
    parser.add_argument("-c", "--collection", default=None,
                        help="collection name (default: $PAPERRAG_COLLECTION or arxiv-rag)")
    parser.add_argument("--scale", type=float, default=2.0,
                        help="Render/crop resolution multiplier (default: 2.0)")
    parser.add_argument("--force", action="store_true",
                        help="Re-extract papers even if already extracted")
    args = parser.parse_args()

    coll = resolve(args.collection)
    pdfs = sorted(coll.papers.glob("*.pdf"))
    if not pdfs:
        sys.exit(f"No PDFs under {coll.papers}/")

    todo, skipped = [], []
    for pdf in pdfs:
        (todo if (args.force or not is_done(coll.extracted, pdf.stem)) else skipped).append(pdf)

    print(f"collection {coll.name!r}: {len(pdfs)} paper(s) — "
          f"{len(todo)} to extract, {len(skipped)} already done.\n")
    for pdf in skipped:
        print(f"skip  {pdf.stem}")

    if not todo:
        print("\nNothing to do.")
        return

    # Import docling lazily (heavy) and build the converter once for the whole batch.
    from extract_paper import build_converter, extract
    converter = build_converter(args.scale)

    failures = []
    for i, pdf in enumerate(todo, 1):
        print(f"\n=== [{i}/{len(todo)}] {pdf.stem} ===")
        try:
            extract(pdf, coll.extracted, args.scale, converter=converter)
        except Exception as e:  # keep going; one bad PDF shouldn't sink the batch
            failures.append(pdf.stem)
            print(f"!! failed: {pdf.stem}: {type(e).__name__}: {e}")

    print(f"\nDone. Extracted {len(todo) - len(failures)}/{len(todo)} paper(s).")
    if failures:
        print("Failed:", ", ".join(failures))
        sys.exit(1)


if __name__ == "__main__":
    main()
