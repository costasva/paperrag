"""Processing step: LLM summaries of papers and of a whole collection.

Two levels:
  papers      For each extracted paper, assemble its text + figure/equation
              descriptions and ask the LLM for a ~one-page summary.
              -> <paper-dir>/summary.md
  collection  Concatenate the per-paper summaries and ask the LLM to find common
              themes, cluster related papers, and introduce the corpus so a reader
              can decide where to drill down.
              -> collections/<name>/summary.md
  all         papers, then collection.

Both are resumable/idempotent: an existing summary is skipped unless --force.
Depends on the describe step — paper summaries fold in whatever figure/equation
descriptions exist, so run this after describe_all has finished a collection
(otherwise re-run affected papers with --force to refresh).

The prompts below are a first stab, meant to be iterated on.

Run:
    uv run summarize.py papers -c IGTI
    uv run summarize.py papers -c IGTI --paper GT2026-174656   # one paper only
    uv run summarize.py collection -c IGTI
    uv run summarize.py all -c IGTI
    uv run summarize.py papers -c IGTI --dry-run     # estimate tokens/cost, no spend
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import anthropic
from dotenv import load_dotenv

from paperrag.collection import resolve
from paperrag.corpus import Document, load_document

load_dotenv()  # ANTHROPIC_API_KEY

MODEL = "claude-sonnet-5"
PRICE_IN_PER_M, PRICE_OUT_PER_M = 2.00, 10.00  # $/1M, Sonnet 5

PAPER_MAX_TOKENS = 900          # output cap: ~one page
COLLECTION_MAX_TOKENS = 8000    # output cap: corpus intro scales with paper count
INPUT_CHAR_CAP = 120_000        # safety cap on assembled paper text (~30k tokens)
EST_PAPER_OUT = 700             # dry-run output projection per paper

# --- prompts (first pass — expect to iterate) --------------------------------

PAPER_SYSTEM = (
    "You are a research assistant. You are given one academic paper: its title, "
    "its text organized by section, and descriptions of its figures and equations. "
    "Write a single-page summary (roughly 400-600 words) for a technical reader who "
    "has not read the paper. Cover: the problem it addresses and why it matters; the "
    "core contribution and method; the key results or findings; and the datasets, "
    "metrics, or notable figures involved, plus any stated limitations. Be concrete "
    "and factual — prefer specific method names, datasets, numbers, and symbols over "
    "vague description, and do not invent anything not supported by the text. Write "
    "2-4 short flowing paragraphs (not a bulleted list). Start directly with the "
    "summary; do not repeat the title or add a preamble."
)

COLLECTION_SYSTEM = (
    "You are a research assistant introducing a collection of academic papers to "
    "someone deciding where to focus their reading. You are given short summaries of "
    "every paper in the collection; each is prefixed with a bracketed reference "
    "number like [3]. A numbered reference table accompanies your write-up, so the "
    "reader uses those numbers to look up a paper and open its full summary.\n\n"
    "CITATION RULE: whenever you mention a paper, cite it by its given bracketed "
    "number, e.g. [3] (cite multiple as [3][7]). Always include the number — never "
    "refer to a paper by title alone. Use the exact numbers from the input; do not "
    "renumber or invent numbers.\n\n"
    "Produce a navigable introduction to the corpus that helps the reader choose "
    "where to drill down — not an exhaustive restatement of each summary:\n"
    "1. Open with one or two sentences characterizing the collection as a whole.\n"
    "2. Identify the common themes, methods, or problem areas that group the papers, "
    "and cluster related papers under each theme (a paper may appear under more than "
    "one). Use a short heading per theme, and cite each paper by its [n].\n"
    "3. Under each theme, give one sentence on what each cited paper contributes and "
    "how they relate or differ.\n"
    "4. Call out notable outliers or unique papers (by [n]) that don't fit the main "
    "themes.\n"
    "5. Close with brief 'where to start' guidance for a few different reader "
    "interests, pointing to specific papers by [n]."
)


@dataclass
class Usage:
    label: str
    tok_in: int
    tok_out: int
    tok_cache_read: int = 0

    @property
    def cost(self) -> float:
        return self.tok_in / 1e6 * PRICE_IN_PER_M + self.tok_out / 1e6 * PRICE_OUT_PER_M


# --- input assembly ----------------------------------------------------------

def paper_input(doc: Document) -> str:
    """Linearize a Document into summarization input: sectioned text + fig/eq notes."""
    lines = [f"Title: {doc.title}", ""]
    cur_section = object()  # sentinel so the first real section (incl. None) prints
    media: list[str] = []
    for b in doc.blocks:
        if b.type in ("figure", "equation"):
            media.append(f"- ({b.type}, page {b.page}): {b.text}")
            continue
        if b.section != cur_section:
            cur_section = b.section
            if b.section:
                lines.append(f"\n## {b.section}")
        lines.append(b.text)
    if media:
        lines.append("\n## Figure and equation descriptions")
        lines.extend(media)
    text = "\n".join(lines)
    return text[:INPUT_CHAR_CAP]


# --- LLM calls ---------------------------------------------------------------

def _complete(client, system: str, user: str, max_tokens: int) -> tuple[str, Usage]:
    resp = client.messages.create(
        model=MODEL, max_tokens=max_tokens, system=system,
        messages=[{"role": "user", "content": user}],
    )
    text = next(b.text for b in resp.content if b.type == "text").strip()
    u = Usage("", resp.usage.input_tokens, resp.usage.output_tokens,
              resp.usage.cache_read_input_tokens or 0)
    return text, u


def _count(client, system: str, user: str) -> int:
    ct = client.messages.count_tokens(
        model=MODEL, system=system, messages=[{"role": "user", "content": user}])
    return ct.input_tokens


# --- paper summaries ---------------------------------------------------------

def _resolve_paper(coll, paper: str) -> Path:
    """Resolve --paper (a dir path, an exact stem, or a unique substring) to a paper dir."""
    p = Path(paper)
    if (p / "manifest.json").exists():
        return p
    if (coll.extracted / paper / "manifest.json").exists():
        return coll.extracted / paper
    matches = [d.parent for d in coll.extracted.glob("*/manifest.json")
               if paper.lower() in d.parent.name.lower()]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        sys.exit(f"No extracted paper matching {paper!r} under {coll.extracted}/")
    sys.exit(f"{paper!r} matches {len(matches)} papers; be more specific:\n  "
             + "\n  ".join(d.name for d in sorted(matches)))


def summarize_papers(coll, client, force: bool, dry_run: bool,
                     limit: int | None = None, paper: str | None = None) -> list[Usage]:
    if paper is not None:
        paper_dirs = [_resolve_paper(coll, paper)]
    else:
        paper_dirs = sorted(p.parent for p in coll.extracted.glob("*/manifest.json"))
        if not paper_dirs:
            sys.exit(f"No extracted papers under {coll.extracted}/")
        if limit is not None:
            paper_dirs = paper_dirs[:limit]

    usages: list[Usage] = []
    for i, d in enumerate(paper_dirs, 1):
        out = d / "summary.md"
        if out.exists() and not force and not dry_run:
            print(f"skip  {d.name}  (summary.md exists)")
            continue

        doc = load_document(d)
        user = paper_input(doc)

        if dry_run:
            tin = _count(client, PAPER_SYSTEM, user)
            usages.append(Usage(d.name, tin, EST_PAPER_OUT))
            print(f"  {tin:>7,} in  {d.name}")
            continue

        text, u = _complete(client, PAPER_SYSTEM, user, PAPER_MAX_TOKENS)
        u.label = d.name
        out.write_text(text + "\n", encoding="utf-8")
        usages.append(u)
        print(f"[{i}/{len(paper_dirs)}] wrote {out}  "
              f"({u.tok_in:,} in / {u.tok_out:,} out)")
    return usages


# --- collection summary ------------------------------------------------------

def summarize_collection(coll, client, force: bool, dry_run: bool) -> list[Usage]:
    paper_dirs = sorted(p.parent for p in coll.extracted.glob("*/manifest.json"))
    # Deterministic numbering over papers-that-have-a-summary, in sorted-stem order.
    # The site builder re-derives the same order from summary_index.json, so the [n]
    # the model writes line up with the reference table.
    entries, missing = [], []
    for d in paper_dirs:
        sm = d / "summary.md"
        if sm.exists():
            entries.append({"n": len(entries) + 1, "stem": d.name,
                            "title": load_document(d).title,
                            "summary": sm.read_text(encoding="utf-8").strip()})
        else:
            missing.append(d.name)

    if not entries:
        sys.exit("No per-paper summaries found. Run `summarize.py papers` first.")
    if missing:
        print(f"warning: {len(missing)} paper(s) have no summary.md and are omitted:")
        for m in missing:
            print(f"  - {m}")

    out = coll.base / "summary.md"
    if out.exists() and not force and not dry_run:
        print(f"collection summary exists at {out} (use --force to regenerate).")
        return []

    user = (f"Here are the per-paper summaries for the collection ({len(entries)} "
            "papers), each prefixed with its reference number:\n\n"
            + "\n\n---\n\n".join(f"[{e['n']}] {e['title']}  ({e['stem']})\n\n{e['summary']}"
                                 for e in entries))

    if dry_run:
        tin = _count(client, COLLECTION_SYSTEM, user)
        print(f"  {tin:>7,} in  (collection of {len(entries)} summaries)")
        return [Usage(f"collection[{coll.name}]", tin, COLLECTION_MAX_TOKENS)]

    text, u = _complete(client, COLLECTION_SYSTEM, user, COLLECTION_MAX_TOKENS)
    u.label = f"collection[{coll.name}]"
    out.write_text(text + "\n", encoding="utf-8")
    # Companion index: authoritative [n] -> paper mapping for the site builder.
    index = [{"n": e["n"], "stem": e["stem"], "title": e["title"]} for e in entries]
    (coll.base / "summary_index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(f"wrote {out}  ({u.tok_in:,} in / {u.tok_out:,} out)")
    print(f"wrote {coll.base / 'summary_index.json'}  ({len(index)} papers)")
    return [u]


# --- report ------------------------------------------------------------------

def report(usages: list[Usage], dry_run: bool) -> None:
    if not usages:
        return
    print(f"\nToken usage{' — DRY RUN (output tokens are estimates)' if dry_run else ''}")
    print(f"  {'item':45} {'in':>10} {'out':>9} {'cached':>9} {'cost $':>9}")
    ti = to = tcr = 0
    tc = 0.0
    for u in usages:
        print(f"  {u.label[:45]:45} {u.tok_in:>10,} {u.tok_out:>9,} "
              f"{u.tok_cache_read:>9,} {u.cost:>9.4f}")
        ti += u.tok_in; to += u.tok_out; tcr += u.tok_cache_read; tc += u.cost
    print(f"  {'TOTAL (' + str(len(usages)) + ' call[s])':45} {ti:>10,} {to:>9,} "
          f"{tcr:>9,} {tc:>9.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize papers and collections with an LLM.")
    parser.add_argument("mode", choices=["papers", "collection", "all"],
                        help="what to summarize")
    parser.add_argument("-c", "--collection", default=None,
                        help="collection name (default: $PAPERRAG_COLLECTION or arxiv-rag)")
    parser.add_argument("--force", action="store_true",
                        help="regenerate summaries that already exist")
    parser.add_argument("--limit", type=int, default=None,
                        help="papers mode: only summarize the first N papers (cheap iteration)")
    parser.add_argument("--paper", default=None,
                        help="papers mode: summarize a single paper (dir path, stem, or "
                             "unique substring of the stem)")
    parser.add_argument("--dry-run", action="store_true",
                        help="estimate input tokens and cost; no API spend")
    args = parser.parse_args()

    coll = resolve(args.collection)
    client = anthropic.Anthropic()

    usages: list[Usage] = []
    if args.mode in ("papers", "all"):
        print(f"=== paper summaries — collection {coll.name!r} ===")
        usages += summarize_papers(coll, client, args.force, args.dry_run,
                                   args.limit, args.paper)
    if args.mode in ("collection", "all"):
        print(f"\n=== collection summary — {coll.name!r} ===")
        usages += summarize_collection(coll, client, args.force, args.dry_run)

    report(usages, args.dry_run)


if __name__ == "__main__":
    main()
