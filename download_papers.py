"""Download papers from arXiv for the RAG corpus.

Uses the `arxiv` package to search the arXiv API (search + pagination), then
fetches each PDF directly from https://arxiv.org/pdf/<id> with requests.

Example:
    uv run download_papers.py "retrieval augmented generation" --max-results 10
    uv run download_papers.py "gas turbine" -c IGTI       # into collections/IGTI/papers/
"""

import argparse
import re
import time
from pathlib import Path

import arxiv
import requests

from paperrag.collection import resolve

PDF_URL = "https://arxiv.org/pdf/{short_id}"
# arXiv asks automated clients to identify themselves and rate-limit.
HEADERS = {"User-Agent": "Paper-RAG/0.1 (mailto:costasva@gmail.com)"}

DEFAULT_QUERY = "retrieval augmented generation"


def slugify(text: str, max_len: int = 80) -> str:
    """Make an arXiv id / title safe to use as a filename."""
    text = re.sub(r"[^\w\s-]", "", text).strip().lower()
    text = re.sub(r"[\s_-]+", "-", text)
    return text[:max_len]


def download_papers(query: str, max_results: int, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)

    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )

    client = arxiv.Client()
    saved: list[Path] = []

    for result in client.results(search):
        short_id = result.get_short_id()  # e.g. "2005.11401v4"
        filename = f"{short_id}-{slugify(result.title)}.pdf"
        target = out_dir / filename

        if target.exists():
            print(f"skip  {filename} (already downloaded)")
            saved.append(target)
            continue

        print(f"get   {result.title!r}")
        resp = requests.get(PDF_URL.format(short_id=short_id),
                            headers=HEADERS, timeout=60)
        resp.raise_for_status()
        target.write_bytes(resp.content)
        saved.append(target)
        time.sleep(1)  # be polite to arXiv between downloads

    print(f"\nDone. {len(saved)} paper(s) in {out_dir}/")
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Download papers from arXiv.")
    parser.add_argument("query", nargs="?", default=DEFAULT_QUERY,
                        help=f"arXiv search query (default: {DEFAULT_QUERY!r})")
    parser.add_argument("-n", "--max-results", type=int, default=10,
                        help="Number of papers to download (default: 10)")
    parser.add_argument("-c", "--collection", default=None,
                        help="collection name (default: $PAPERRAG_COLLECTION or arxiv-rag)")
    parser.add_argument("-o", "--out-dir", type=Path, default=None,
                        help="Output directory (default: collections/<collection>/papers)")
    args = parser.parse_args()

    out_dir = args.out_dir or resolve(args.collection).papers
    download_papers(args.query, args.max_results, out_dir)


if __name__ == "__main__":
    main()
