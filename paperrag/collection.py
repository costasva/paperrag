"""Collections: independent paper corpora sharing one codebase + configs.

Each collection is a self-contained data unit under collections/<name>/ holding
its own papers, extracted artifacts, gold set, and eval runs:

    collections/<name>/
        papers/            source PDFs
        extracted/         per-paper extraction (document.md, descriptions.json, …)
        eval/queries.jsonl synthetic gold set (per-corpus — metrics aren't
                           comparable across different corpora)
        runs/              chunk dumps, embedding cache, metrics, leaderboard

Experiment configs (config/experiments/*.yaml) are deliberately NOT here — a
chunker/embedder/fusion strategy is corpus-independent, so the same `baseline`
runs against every collection. What's per-collection is the data and the scores.

The active collection is chosen by --collection / -c on the CLI (or the
PAPERRAG_COLLECTION env var), defaulting to `arxiv-rag`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

COLLECTIONS_DIR = Path("collections")
DEFAULT_COLLECTION = os.environ.get("PAPERRAG_COLLECTION", "arxiv-rag")


@dataclass(frozen=True)
class Collection:
    """Path resolver for one corpus. All artifacts hang off collections/<name>/."""

    name: str

    @property
    def base(self) -> Path:
        return COLLECTIONS_DIR / self.name

    @property
    def papers(self) -> Path:
        return self.base / "papers"

    @property
    def extracted(self) -> Path:
        return self.base / "extracted"

    @property
    def runs(self) -> Path:
        return self.base / "runs"

    @property
    def gold(self) -> Path:
        return self.base / "eval" / "queries.jsonl"


def resolve(name: str | None = None) -> Collection:
    """Resolve a collection by name, falling back to the default."""
    return Collection(name or DEFAULT_COLLECTION)


def list_collections() -> list[str]:
    """Names of collections that have been extracted at least once."""
    if not COLLECTIONS_DIR.exists():
        return []
    return sorted(
        p.name for p in COLLECTIONS_DIR.iterdir()
        if p.is_dir() and (p / "extracted").is_dir()
    )
