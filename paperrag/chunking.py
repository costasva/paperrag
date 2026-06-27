"""Stage 2 (chunking): Block -> Chunk strategies, selected by name in RunConfig.

A Chunk is the unit that gets indexed and retrieved. It keeps full provenance
(paper, pages, originating block ids) so every retrieval result is citable.

Strategies registered here (config field `chunker`):
  - by_section : group a section's text blocks into one chunk; figures,
                 equations, and tables stay standalone (so they're separable).
  - by_block   : one chunk per block (paragraph, table, figure, equation).
  - fixed_window : greedily pack blocks up to ~max_tokens, with block overlap.

Add a new strategy = one function + @chunkers.register("name"). No other code
changes; it becomes selectable from a config file immediately.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .config import Registry
from .corpus import Block, Document

chunkers = Registry("chunker")

STANDALONE = {"figure", "equation"}  # never merged into a section chunk


@dataclass
class Chunk:
    id: str
    paper_id: str
    text: str                       # indexed text (after augmentation)
    raw_text: str                   # pre-augmentation text
    block_ids: list[str]
    types: list[str]                # block types present
    pages: list[int] = field(default_factory=list)
    section: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


def est_tokens(text: str) -> int:
    """Cheap token estimate (~4 chars/token) — avoids an API call during chunking."""
    return max(1, len(text) // 4)


def _pages(blocks: list[Block]) -> list[int]:
    return sorted({b.page for b in blocks if b.page is not None})


def _mk(doc: Document, blocks: list[Block], idx: int) -> Chunk:
    text = "\n\n".join(b.text for b in blocks)
    meta = {"title": doc.title}
    crops = [b.crop for b in blocks if b.crop]
    if crops:
        meta["crops"] = crops
    return Chunk(
        id=f"{doc.paper_id}::c{idx:04d}",
        paper_id=doc.paper_id,
        text=text,
        raw_text=text,
        block_ids=[b.id for b in blocks],
        types=sorted({b.type for b in blocks}),
        pages=_pages(blocks),
        section=blocks[0].section,
        meta=meta,
    )


@chunkers.register("by_section")
def by_section(doc: Document, blocks: list[Block], params: dict) -> list[Chunk]:
    chunks: list[Chunk] = []
    buf: list[Block] = []
    cur: str | None = None
    idx = 0

    def flush():
        nonlocal idx, buf
        if buf:
            chunks.append(_mk(doc, buf, idx))
            idx += 1
            buf = []

    for b in blocks:
        if b.type in STANDALONE:
            flush()
            chunks.append(_mk(doc, [b], idx))
            idx += 1
        elif buf and b.section != cur:
            flush()
            cur, buf = b.section, [b]
        else:
            if not buf:
                cur = b.section
            buf.append(b)
    flush()
    return chunks


@chunkers.register("by_block")
def by_block(doc: Document, blocks: list[Block], params: dict) -> list[Chunk]:
    return [_mk(doc, [b], i) for i, b in enumerate(blocks)]


@chunkers.register("fixed_window")
def fixed_window(doc: Document, blocks: list[Block], params: dict) -> list[Chunk]:
    """Greedily pack blocks up to max_tokens; carry the last block as overlap.

    Standalone blocks (figures/equations/tables) are emitted on their own so a
    window never straddles an image description. `max_tokens` default 350.
    """
    max_tokens = params.get("max_tokens", 350)
    overlap = params.get("overlap_blocks", 1)
    standalone = STANDALONE | ({"table"} if params.get("isolate_tables") else set())

    chunks: list[Chunk] = []
    buf: list[Block] = []
    tok = 0
    idx = 0

    def flush(carry: bool):
        nonlocal idx, buf, tok
        if buf:
            chunks.append(_mk(doc, buf, idx))
            idx += 1
            buf = buf[-overlap:] if (carry and overlap) else []
            tok = sum(est_tokens(b.text) for b in buf)

    for b in blocks:
        if b.type in standalone:
            flush(carry=False)
            chunks.append(_mk(doc, [b], idx))
            idx += 1
            continue
        bt = est_tokens(b.text)
        if buf and tok + bt > max_tokens:
            flush(carry=True)
        buf.append(b)
        tok += bt
    flush(carry=False)
    return chunks
