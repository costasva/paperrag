"""Run describe_figures.py across every extracted paper, skipping finished ones.

A paper is "done" when its descriptions.json has an entry for every figure and
equation crop in its manifest.json. Papers that are partially done are still
run — describe_figures.py resumes them, skipping crops it already described.

Run:
    uv run describe_all.py
    uv run describe_all.py --dry-run                 # estimate all, no API spend
    uv run describe_all.py --root extracted
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def crops_in_manifest(manifest: dict) -> list[str]:
    crops: list[str] = []
    for page in manifest["pages"]:
        crops.extend(page["figures"])
        crops.extend(page["equations"])
    return crops


def is_done(paper_dir: Path) -> bool:
    manifest = json.loads((paper_dir / "manifest.json").read_text())
    crops = crops_in_manifest(manifest)
    if not crops:
        return True  # nothing to describe (e.g. vector-only / text-only paper)
    desc_path = paper_dir / "descriptions.json"
    if not desc_path.exists():
        return False
    described = json.loads(desc_path.read_text())
    return all(c in described for c in crops)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch-run describe_figures.py over all extracted papers.")
    parser.add_argument("--root", type=Path, default=Path("extracted"),
                        help="Root holding per-paper folders (default: extracted/)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Forward --dry-run to each paper (estimate only, no spend)")
    args = parser.parse_args()

    paper_dirs = sorted(p.parent for p in args.root.glob("*/manifest.json"))
    if not paper_dirs:
        sys.exit(f"No papers with manifest.json under {args.root}/")

    todo, skipped = [], []
    for d in paper_dirs:
        (skipped if (is_done(d) and not args.dry_run) else todo).append(d)

    print(f"{len(paper_dirs)} paper(s): {len(todo)} to process, "
          f"{len(skipped)} already done.\n")
    for d in skipped:
        print(f"skip paper  {d.name}")

    failures = []
    for i, d in enumerate(todo, 1):
        print(f"\n=== [{i}/{len(todo)}] {d.name} ===")
        cmd = ["uv", "run", "describe_figures.py", str(d)]
        if args.dry_run:
            cmd.append("--dry-run")
        if subprocess.run(cmd).returncode != 0:
            failures.append(d.name)
            print(f"!! failed: {d.name}")

    print(f"\nDone. Processed {len(todo) - len(failures)}/{len(todo)} paper(s).")
    if failures:
        print("Failed:", ", ".join(failures))
        sys.exit(1)


if __name__ == "__main__":
    main()
