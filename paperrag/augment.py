"""Stage 2/3 transforms: block filters (pre-chunk) and chunk augmenters (post-chunk).

Two registries, both config-driven and toggleable:

  block_filters  (config `block_filters`): run on the doc model BEFORE chunking.
    - drop_frontmatter : remove short non-prose fragments (author/email/
      affiliation lines) the markdown parse produces. Heuristic, tunable via
      chunk_params.frontmatter_min_words.

  augmenters  (config `augmenters`): rewrite a chunk's indexed text AFTER
    chunking. Provenance (raw_text, block_ids) is preserved untouched.
    - prepend_section_path : prefix "Title > Section" so a bare chunk carries
      its location (helps both lexical and dense retrieval).
    - prepend_title        : prefix the paper title only.

Add one = a function + @registry.register("name").
"""

from __future__ import annotations

import re

from .config import Registry
from .corpus import Block
from .chunking import Chunk

block_filters = Registry("block_filter")
augmenters = Registry("augmenter")

_EMAIL = re.compile(r"\S+@\S+")


# --- block filters (pre-chunk) -----------------------------------------------

@block_filters.register("drop_frontmatter")
def drop_frontmatter(blocks: list[Block], params: dict) -> list[Block]:
    """Drop short paragraph fragments and email/affiliation lines.

    Only touches `paragraph` blocks — tables, figures, equations are never
    dropped. A paragraph is dropped if it has fewer than `frontmatter_min_words`
    words or contains an email address.
    """
    min_words = params.get("frontmatter_min_words", 6)
    kept = []
    for b in blocks:
        if b.type == "paragraph":
            if _EMAIL.search(b.text) or len(b.text.split()) < min_words:
                continue
        kept.append(b)
    return kept


def apply_block_filters(blocks: list[Block], names, params: dict) -> list[Block]:
    for name in names:
        blocks = block_filters.get(name)(blocks, params)
    return blocks


# --- chunk augmenters (post-chunk) -------------------------------------------

@augmenters.register("prepend_section_path")
def prepend_section_path(chunk: Chunk, params: dict) -> None:
    parts = [chunk.meta.get("title"), chunk.section]
    prefix = " > ".join(p for p in parts if p)
    if prefix:
        chunk.text = f"{prefix}\n\n{chunk.text}"


@augmenters.register("prepend_title")
def prepend_title(chunk: Chunk, params: dict) -> None:
    title = chunk.meta.get("title")
    if title:
        chunk.text = f"{title}\n\n{chunk.text}"


def apply_augmenters(chunk: Chunk, names, params: dict) -> None:
    for name in names:
        augmenters.get(name)(chunk, params)
