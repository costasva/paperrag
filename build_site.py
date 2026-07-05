"""Post-summarization: build a static website for a collection's summaries.

Consumes what `summarize.py collection` produced (no LLM calls here):
  collections/<name>/summary.md          collection overview, citing papers as [n]
  collections/<name>/summary_index.json  authoritative [n] -> {stem, title} mapping
  collections/<name>/extracted/<stem>/summary.md   per-paper summaries

and writes a self-contained static site:
  collections/<name>/site/index.html         overview + numbered paper table
  collections/<name>/site/papers/<stem>.html  one page per paper summary

On index.html the [n] citations in the overview are hyperlinked to each paper's
page, and the table lists every paper by its number and title. Open it with:
    open collections/<name>/site/index.html      # macOS

Run:
    uv run build_site.py -c IGTI
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
from pathlib import Path

from markdown_it import MarkdownIt

from paperrag.collection import resolve

_md = MarkdownIt("commonmark").enable("table")

CSS = """
:root { --fg:#1a1a1a; --muted:#666; --accent:#2563eb; --line:#e5e7eb; --bg:#fff; }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--fg);
  font: 16px/1.65 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
.wrap { max-width: 820px; margin: 0 auto; padding: 3rem 1.5rem 6rem; }
h1 { font-size: 1.9rem; line-height:1.2; margin: 0 0 .3rem; }
h2 { font-size: 1.3rem; margin: 2.2rem 0 .6rem; padding-top:.4rem; border-top:1px solid var(--line); }
h3 { font-size: 1.08rem; margin: 1.4rem 0 .4rem; }
p, li { color: #222; }
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
code { background:#f3f4f6; padding:.1em .35em; border-radius:4px; font-size:.9em; }
.crumb { font-size:.9rem; color:var(--muted); margin-bottom:1.5rem; }
.sub { color:var(--muted); margin:.2rem 0 2rem; }
a.ref { font-variant-numeric: tabular-nums; font-weight:600; white-space:nowrap;
  text-decoration:none; }
table { border-collapse: collapse; width:100%; margin-top:.5rem; }
th, td { text-align:left; padding:.55rem .6rem; border-bottom:1px solid var(--line);
  vertical-align:baseline; }
th { font-size:.8rem; text-transform:uppercase; letter-spacing:.04em; color:var(--muted); }
td.num { width:3rem; color:var(--muted); font-variant-numeric: tabular-nums; }
td.stem { color:var(--muted); font-size:.85rem; }
"""


def page(title: str, body: str, css_href: str) -> str:
    return (f"<!doctype html>\n<html lang=en>\n<head>\n<meta charset=utf-8>\n"
            f"<meta name=viewport content=\"width=device-width, initial-scale=1\">\n"
            f"<title>{html.escape(title)}</title>\n"
            f"<link rel=stylesheet href=\"{css_href}\">\n</head>\n"
            f"<body>\n<div class=wrap>\n{body}\n</div>\n</body>\n</html>\n")


def linkify_refs(rendered_html: str, n_to_stem: dict[int, str]) -> str:
    """Turn [n] citations in the rendered overview into links to each paper page."""
    def repl(m: re.Match) -> str:
        n = int(m.group(1))
        stem = n_to_stem.get(n)
        if stem is None:
            return m.group(0)
        return f'<a class="ref" href="papers/{stem}.html">[{n}]</a>'
    return re.sub(r"\[(\d+)\]", repl, rendered_html)


def build(coll) -> None:
    summary_md = coll.base / "summary.md"
    index_json = coll.base / "summary_index.json"
    if not summary_md.exists() or not index_json.exists():
        sys.exit(f"Missing {summary_md} or {index_json}. "
                 f"Run `summarize.py collection -c {coll.name}` first.")

    index = json.loads(index_json.read_text(encoding="utf-8"))
    n_to_stem = {e["n"]: e["stem"] for e in index}

    site = coll.base / "site"
    papers_dir = site / "papers"
    papers_dir.mkdir(parents=True, exist_ok=True)
    (site / "style.css").write_text(CSS, encoding="utf-8")

    # --- per-paper pages ---
    built = 0
    for e in index:
        sm = coll.extracted / e["stem"] / "summary.md"
        if not sm.exists():
            print(f"warning: no summary.md for {e['stem']}, skipping its page")
            continue
        body = (f'<div class=crumb><a href="../index.html">&larr; {html.escape(coll.name)} '
                f'overview</a></div>\n'
                f'<h1>{html.escape(e["title"])}</h1>\n'
                f'<p class=sub>Paper [{e["n"]}] · <code>{html.escape(e["stem"])}</code></p>\n'
                f'{_md.render(sm.read_text(encoding="utf-8"))}')
        (papers_dir / f"{e['stem']}.html").write_text(
            page(e["title"], body, "../style.css"), encoding="utf-8")
        built += 1

    # --- index page: overview (with linkified [n]) + paper table ---
    overview = linkify_refs(_md.render(summary_md.read_text(encoding="utf-8")), n_to_stem)
    rows = "\n".join(
        f'<tr><td class=num><a href="papers/{e["stem"]}.html">{e["n"]}</a></td>'
        f'<td><a href="papers/{e["stem"]}.html">{html.escape(e["title"])}</a></td>'
        f'<td class=stem>{html.escape(e["stem"])}</td></tr>'
        for e in index)
    body = (f'<h1>{html.escape(coll.name)}</h1>\n'
            f'<p class=sub>{len(index)} papers</p>\n'
            f'{overview}\n'
            f'<h2>Papers</h2>\n'
            f'<table>\n<thead><tr><th>#</th><th>Title</th><th>ID</th></tr></thead>\n'
            f'<tbody>\n{rows}\n</tbody>\n</table>')
    (site / "index.html").write_text(
        page(f"{coll.name} — overview", body, "style.css"), encoding="utf-8")

    print(f"Built site for {coll.name!r}: {built} paper page(s)")
    print(f"  {site / 'index.html'}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a static website from a collection's summaries.")
    parser.add_argument("-c", "--collection", default=None,
                        help="collection name (default: $PAPERRAG_COLLECTION or arxiv-rag)")
    args = parser.parse_args()
    build(resolve(args.collection))


if __name__ == "__main__":
    main()
