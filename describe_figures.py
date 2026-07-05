"""Phase: VLM-describe each figure and equation crop for a single paper.

For every figure/equation in a paper's extracted/ folder, send Claude Sonnet 4.6:
  - the full-page render  (context: caption, surrounding text)
  - the regional crop     (the figure/equation itself)
  - the page's plain text  (caption + prose that defines symbols)
and ask for a retrieval-oriented description. One VLM call per crop.

Results are written to:
  <paper-dir>/descriptions.json   crop path -> description (machine-readable)
  <paper-dir>/descriptions.md     crop + description side by side (for inspection)

The core is exposed as describe_paper() so batch drivers (describe_all.py) can call
it in-process and aggregate the returned Usage across papers.

Requires ANTHROPIC_API_KEY (loaded from a .env file in the project if present).

Run:
    uv run describe_figures.py extracted/<paper-stem>
    uv run describe_figures.py extracted/<paper-stem> --limit 3   # first 3 only (cheap check)
    uv run describe_figures.py extracted/<paper-stem> --dry-run    # estimate tokens/cost, no API spend
    uv run describe_figures.py extracted/<paper-stem> --skip equation  # ignore equation crops
"""

import argparse
import base64
import json
from dataclasses import dataclass
from pathlib import Path

import anthropic
from dotenv import load_dotenv

load_dotenv()  # pick up ANTHROPIC_API_KEY from a .env file in the project

MODEL = "claude-sonnet-4-6"

# Claude Sonnet 4.6 pricing, USD per 1M tokens (input / output).
PRICE_IN_PER_M = 3.00
PRICE_OUT_PER_M = 15.00
# Rough output size per description for dry-run projection (real runs report actuals).
EST_OUTPUT_TOKENS = 250

SYSTEM = (
    "You write concise descriptions of figures and equations extracted from "
    "academic papers. Your descriptions become searchable chunks in a retrieval "
    "index, so they must be factual and information-dense, not conversational. "
    "For a figure, state: what it depicts, the key components/axes/quantities, and "
    "the one-line takeaway. For an equation, state: what it computes, what each "
    "symbol denotes, and its role in the method. Use the full-page image and the "
    "page text for context (captions, symbol definitions). Do not invent details "
    "that are not supported by the inputs. Respond with the description only."
)


@dataclass
class Usage:
    """Token accounting for one paper's describe run (live or dry-run)."""
    paper: str
    n_crops: int          # crops in scope this run (after --skip / --limit)
    n_described: int      # crops actually sent to the VLM this run (0 if all cached)
    tok_in: int           # input tokens: real (live) or counted (dry-run)
    tok_out: int          # output tokens: real (live) or projected (dry-run)
    tok_cache_read: int   # cached input tokens (live only)
    dry_run: bool

    @property
    def cost(self) -> float:
        return self.tok_in / 1e6 * PRICE_IN_PER_M + self.tok_out / 1e6 * PRICE_OUT_PER_M


def img_block(path: Path) -> dict:
    data = base64.standard_b64encode(path.read_bytes()).decode("utf-8")
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": data},
    }


def build_messages(page_png: Path, crop_png: Path, page_text: str, kind: str) -> list:
    content = [
        {"type": "text",
         "text": f"Image 1 is the full page (context only). "
                 f"Image 2 is the specific {kind} to describe."},
        img_block(page_png),
        img_block(crop_png),
        {"type": "text",
         "text": f"Page text for context:\n\n{page_text}\n\n"
                 f"Describe the {kind} shown in image 2."},
    ]
    return [{"role": "user", "content": content}]


def describe(client, messages: list):
    """Returns (description_text, usage) for one crop."""
    resp = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        system=SYSTEM,
        messages=messages,
    )
    text = next(b.text for b in resp.content if b.type == "text").strip()
    return text, resp.usage


def _build_work(manifest: dict, skip: set, limit: int | None):
    """(kind, crop_rel, page_no, render_rel) work list, in page order, after skip/limit."""
    work: list[tuple[str, str, int, str]] = []
    for page in manifest["pages"]:
        if "figure" not in skip:
            for fig in page["figures"]:
                work.append(("figure", fig, page["page"], page["render"]))
        if "equation" not in skip:
            for eq in page["equations"]:
                work.append(("equation", eq, page["page"], page["render"]))
    return work[:limit] if limit is not None else work


def describe_paper(paper_dir: Path, skip: set = frozenset(), limit: int | None = None,
                   dry_run: bool = False, client=None, verbose: bool = True) -> Usage:
    """Describe one paper's crops (or estimate, if dry_run). Returns a Usage record.

    Resumable: crops already in descriptions.json are skipped. A shared client can
    be passed by a batch driver to reuse one connection across papers.
    """
    manifest = json.loads((paper_dir / "manifest.json").read_text(encoding="utf-8"))
    client = client or anthropic.Anthropic()
    work = _build_work(manifest, set(skip), limit)

    page_text_cache: dict[int, str] = {}

    def page_text(page_no: int) -> str:
        if page_no not in page_text_cache:
            tf = paper_dir / "text" / f"page-{page_no:03d}.txt"
            page_text_cache[page_no] = tf.read_text(encoding="utf-8") if tf.exists() else ""
        return page_text_cache[page_no]

    # --- dry run: count input tokens per crop, project cost, spend nothing ---
    if dry_run:
        total_in = 0
        for kind, crop_rel, page_no, render_rel in work:
            messages = build_messages(paper_dir / render_rel, paper_dir / crop_rel,
                                      page_text(page_no), kind)
            ct = client.messages.count_tokens(model=MODEL, system=SYSTEM, messages=messages)
            total_in += ct.input_tokens
            if verbose:
                print(f"  {ct.input_tokens:>6} in  {crop_rel}")
        return Usage(paper=manifest["paper"], n_crops=len(work), n_described=len(work),
                     tok_in=total_in, tok_out=len(work) * EST_OUTPUT_TOKENS,
                     tok_cache_read=0, dry_run=True)

    out_json = paper_dir / "descriptions.json"
    descriptions: dict[str, str] = {}
    if out_json.exists():
        descriptions = json.loads(out_json.read_text(encoding="utf-8"))  # resume / skip done

    done = 0
    tok_in = tok_out = tok_cache_read = 0
    for kind, crop_rel, page_no, render_rel in work:
        if crop_rel in descriptions:
            if verbose:
                print(f"skip  {crop_rel}")
            continue

        messages = build_messages(paper_dir / render_rel, paper_dir / crop_rel,
                                  page_text(page_no), kind)
        text, usage = describe(client, messages)
        descriptions[crop_rel] = text
        out_json.write_text(json.dumps(descriptions, indent=2), encoding="utf-8")  # save after each

        tok_in += usage.input_tokens
        tok_out += usage.output_tokens
        tok_cache_read += usage.cache_read_input_tokens or 0
        if verbose:
            print(f"desc  {crop_rel}  ({usage.input_tokens} in / {usage.output_tokens} out)")
        done += 1

    # Human-readable markdown for inspection (ordered by the work list).
    lines = [f"# Descriptions — {manifest['paper']}\n"]
    for kind, crop_rel, page_no, _render in work:
        if crop_rel not in descriptions:
            continue
        lines.append(f"## {kind} — page {page_no} — `{crop_rel}`\n")
        lines.append(f"![{crop_rel}]({crop_rel})\n")
        lines.append(descriptions[crop_rel] + "\n")
    (paper_dir / "descriptions.md").write_text("\n".join(lines), encoding="utf-8")

    return Usage(paper=manifest["paper"], n_crops=len(work), n_described=done,
                 tok_in=tok_in, tok_out=tok_out, tok_cache_read=tok_cache_read,
                 dry_run=False)


def format_report(usages: list[Usage], title: str = "Token usage") -> str:
    """Per-paper table + totals, for both single-paper and batch drivers."""
    if not usages:
        return f"{title}: (no papers)"
    dry = any(u.dry_run for u in usages)
    lines = [f"\n{title}"
             f"{' — DRY RUN (output tokens are estimates)' if dry else ''}"]
    lines.append(f"  {'paper':45} {'crops':>5} {'in':>10} {'out':>9} "
                 f"{'cached':>9} {'cost $':>9}")
    ti = to = tc = tcr = ncrops = 0
    for u in usages:
        lines.append(f"  {u.paper[:45]:45} {u.n_described:>5} {u.tok_in:>10,} "
                     f"{u.tok_out:>9,} {u.tok_cache_read:>9,} {u.cost:>9.4f}")
        ti += u.tok_in; to += u.tok_out; tcr += u.tok_cache_read
        tc += u.cost; ncrops += u.n_described
    lines.append(f"  {'TOTAL (' + str(len(usages)) + ' paper[s])':45} {ncrops:>5} "
                 f"{ti:>10,} {to:>9,} {tcr:>9,} {tc:>9.4f}")
    if dry:
        lines.append("  (output projected @ %d tok/crop; real runs report actuals)"
                     % EST_OUTPUT_TOKENS)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Describe figure/equation crops for one paper with a VLM.")
    parser.add_argument("paper_dir", type=Path,
                        help="A paper folder under extracted/ (contains manifest.json)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Only process the first N crops (cheap inspection run)")
    parser.add_argument("--skip", action="append", default=[],
                        choices=["figure", "equation"],
                        help="Skip a crop kind entirely, e.g. --skip equation (repeatable)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Estimate input tokens and cost with count_tokens; no API spend")
    args = parser.parse_args()

    if not (args.paper_dir / "manifest.json").exists():
        parser.error(f"no manifest.json in {args.paper_dir}")

    skip = set(args.skip)
    if skip:
        print(f"skipping crop kind(s): {', '.join(sorted(skip))}")

    u = describe_paper(args.paper_dir, skip=skip, limit=args.limit, dry_run=args.dry_run)

    if not args.dry_run:
        print(f"\nDescribed {u.n_described} new crop(s); "
              f"{u.n_crops} crop(s) in scope.")
        print(f"  {args.paper_dir / 'descriptions.json'}")
        print(f"  {args.paper_dir / 'descriptions.md'}")
    print(format_report([u], title=f"Token usage — {args.paper_dir.name}"))


if __name__ == "__main__":
    main()
