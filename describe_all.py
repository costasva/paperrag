"""Run the VLM captioner across every extracted paper in a collection.

A paper is "done" when its descriptions.json covers every in-scope crop in its
manifest (figures + equations, minus any --skip kind). Papers already done are
skipped; partially-done papers resume (describe_paper skips crops it already has).

Calls describe_paper() in-process so it can aggregate token usage into a per-paper
+ total report at the end. One Anthropic client is shared across all papers; a
paper that fails is logged and the batch continues.

Run:
    uv run describe_all.py                           # active/default collection
    uv run describe_all.py -c IGTI                   # a specific collection
    uv run describe_all.py -c IGTI --skip equation   # caption figures only, ignore equations
    uv run describe_all.py --dry-run                 # estimate all, no API spend
"""

import argparse
import json
import sys
from pathlib import Path

from paperrag.collection import resolve


def crops_in_manifest(manifest: dict, skip: set[str] = frozenset()) -> list[str]:
    crops: list[str] = []
    for page in manifest["pages"]:
        if "figure" not in skip:
            crops.extend(page["figures"])
        if "equation" not in skip:
            crops.extend(page["equations"])
    return crops


def is_done(paper_dir: Path, skip: set[str] = frozenset()) -> bool:
    manifest = json.loads((paper_dir / "manifest.json").read_text(encoding="utf-8"))
    crops = crops_in_manifest(manifest, skip)
    if not crops:
        return True  # nothing to describe (skipped, or text-only paper)
    desc_path = paper_dir / "descriptions.json"
    if not desc_path.exists():
        return False
    described = json.loads(desc_path.read_text(encoding="utf-8"))
    return all(c in described for c in crops)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch-run the VLM captioner over all extracted papers in a collection.")
    parser.add_argument("-c", "--collection", default=None,
                        help="collection name (default: $PAPERRAG_COLLECTION or arxiv-rag)")
    parser.add_argument("--root", type=Path, default=None,
                        help="Root holding per-paper folders "
                             "(default: collections/<collection>/extracted)")
    parser.add_argument("--skip", action="append", default=[],
                        choices=["figure", "equation"],
                        help="Skip a crop kind for all papers, e.g. --skip equation (repeatable)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Estimate tokens/cost for every paper; no API spend")
    args = parser.parse_args()

    skip = set(args.skip)
    root = args.root or resolve(args.collection).extracted
    paper_dirs = sorted(p.parent for p in root.glob("*/manifest.json"))
    if not paper_dirs:
        sys.exit(f"No papers with manifest.json under {root}/")

    # On a dry run, estimate every paper; otherwise skip the already-complete ones.
    todo, skipped = [], []
    for d in paper_dirs:
        (skipped if (is_done(d, skip) and not args.dry_run) else todo).append(d)

    if skip:
        print(f"skipping crop kind(s): {', '.join(sorted(skip))}")
    print(f"{len(paper_dirs)} paper(s): {len(todo)} to process, "
          f"{len(skipped)} already done.\n")
    for d in skipped:
        print(f"skip paper  {d.name}")

    if not todo:
        print("\nNothing to do.")
        return

    # Import lazily and share one client across the batch.
    import anthropic
    from describe_figures import Usage, describe_paper, format_report

    client = anthropic.Anthropic()
    usages: list[Usage] = []
    failures = []
    for i, d in enumerate(todo, 1):
        print(f"\n=== [{i}/{len(todo)}] {d.name} ===")
        try:
            usages.append(describe_paper(d, skip=skip, dry_run=args.dry_run,
                                         client=client))
        except Exception as e:  # keep going; one bad paper shouldn't sink the batch
            failures.append(d.name)
            print(f"!! failed: {d.name}: {type(e).__name__}: {e}")

    verb = "Estimated" if args.dry_run else "Processed"
    print(f"\n{verb} {len(usages)}/{len(todo)} paper(s).")
    print(format_report(usages, title=f"Token usage — collection {resolve(args.collection).name!r}"))
    if failures:
        print("\nFailed:", ", ".join(failures))
        sys.exit(1)


if __name__ == "__main__":
    main()
