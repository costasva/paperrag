"""Phase: VLM-describe each figure and equation crop for a single paper.

For every figure/equation in a paper's extracted/ folder, send Claude Sonnet 4.6:
  - the full-page render  (context: caption, surrounding text)
  - the regional crop     (the figure/equation itself)
  - the page's plain text  (caption + prose that defines symbols)
and ask for a retrieval-oriented description. One VLM call per crop.

Results are written to:
  <paper-dir>/descriptions.json   crop path -> description (machine-readable)
  <paper-dir>/descriptions.md     crop + description side by side (for inspection)

Requires ANTHROPIC_API_KEY (loaded from a .env file in the project if present).

Run:
    uv run describe_figures.py extracted/<paper-stem>
    uv run describe_figures.py extracted/<paper-stem> --limit 3   # first 3 only (cheap check)
    uv run describe_figures.py extracted/<paper-stem> --dry-run    # estimate tokens/cost, no API spend
"""

import argparse
import base64
import json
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Describe figure/equation crops for one paper with a VLM.")
    parser.add_argument("paper_dir", type=Path,
                        help="A paper folder under extracted/ (contains manifest.json)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Only process the first N crops (cheap inspection run)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Estimate input tokens and cost with count_tokens; no API spend")
    args = parser.parse_args()

    manifest_path = args.paper_dir / "manifest.json"
    if not manifest_path.exists():
        parser.error(f"no manifest.json in {args.paper_dir}")

    manifest = json.loads(manifest_path.read_text())
    client = anthropic.Anthropic()

    # Flatten to a work list of (kind, crop_rel, page_no, render_rel) preserving page order.
    work: list[tuple[str, str, int, str]] = []
    for page in manifest["pages"]:
        for fig in page["figures"]:
            work.append(("figure", fig, page["page"], page["render"]))
        for eq in page["equations"]:
            work.append(("equation", eq, page["page"], page["render"]))

    if args.limit is not None:
        work = work[: args.limit]

    page_text_cache: dict[int, str] = {}

    def page_text(page_no: int) -> str:
        if page_no not in page_text_cache:
            tf = args.paper_dir / "text" / f"page-{page_no:03d}.txt"
            page_text_cache[page_no] = tf.read_text() if tf.exists() else ""
        return page_text_cache[page_no]

    # --- dry run: count input tokens per crop, project cost, spend nothing ---
    if args.dry_run:
        total_in = 0
        for kind, crop_rel, page_no, render_rel in work:
            messages = build_messages(args.paper_dir / render_rel,
                                      args.paper_dir / crop_rel,
                                      page_text(page_no), kind)
            ct = client.messages.count_tokens(
                model=MODEL, system=SYSTEM, messages=messages)
            total_in += ct.input_tokens
            print(f"  {ct.input_tokens:>6} in  {crop_rel}")
        n = len(work)
        est_out = n * EST_OUTPUT_TOKENS
        cost_in = total_in / 1e6 * PRICE_IN_PER_M
        cost_out = est_out / 1e6 * PRICE_OUT_PER_M
        print(f"\nDRY RUN — {n} crop(s), model {MODEL}")
        print(f"  input tokens (counted):  {total_in:,}  ->  ${cost_in:.4f}")
        print(f"  output tokens (est. @{EST_OUTPUT_TOKENS}/crop): {est_out:,}  ->  ${cost_out:.4f}")
        print(f"  projected total: ${cost_in + cost_out:.4f}  (output is an estimate)")
        return

    out_json = args.paper_dir / "descriptions.json"
    descriptions: dict[str, str] = {}
    if out_json.exists():
        descriptions = json.loads(out_json.read_text())  # resume / skip done

    done = 0
    tok_in = tok_out = tok_cache_read = 0
    for kind, crop_rel, page_no, render_rel in work:
        if crop_rel in descriptions:
            print(f"skip  {crop_rel}")
            continue

        messages = build_messages(args.paper_dir / render_rel,
                                  args.paper_dir / crop_rel,
                                  page_text(page_no), kind)
        text, usage = describe(client, messages)
        descriptions[crop_rel] = text
        out_json.write_text(json.dumps(descriptions, indent=2))  # save after each

        tok_in += usage.input_tokens
        tok_out += usage.output_tokens
        tok_cache_read += usage.cache_read_input_tokens or 0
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
    (args.paper_dir / "descriptions.md").write_text("\n".join(lines))

    cost = tok_in / 1e6 * PRICE_IN_PER_M + tok_out / 1e6 * PRICE_OUT_PER_M
    print(f"\nDescribed {done} new crop(s); {len(descriptions)} total.")
    if done:
        print(f"Token usage (this run): {tok_in:,} in"
              f"{f' ({tok_cache_read:,} cached)' if tok_cache_read else ''}"
              f" / {tok_out:,} out  ->  ${cost:.4f}")
    print(f"  {out_json}")
    print(f"  {args.paper_dir / 'descriptions.md'}")


if __name__ == "__main__":
    main()
