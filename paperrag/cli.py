"""Paper-RAG command line.

Drives the pipeline from named config files (config/experiments/<name>.yaml),
with inline `--set` overrides for quick sweeps. Index/query/eval subcommands
will be added as those stages land.

    uv run -m paperrag.cli configs
    uv run -m paperrag.cli show baseline
    uv run -m paperrag.cli chunk baseline
    uv run -m paperrag.cli chunk baseline --set chunker=fixed_window --set chunk_params.max_tokens=300
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

# Importing these modules registers their strategies into the registries.
from . import augment, chunking  # noqa: F401
from .chunking import est_tokens
from .collection import list_collections, resolve
from .config import CONFIG_DIR, RunConfig, apply_overrides, load_config
from .pipeline import build_chunks, build_indexes, chunks_path


def _resolve(args) -> RunConfig:
    config = load_config(args.config)
    if args.set:
        config = apply_overrides(config, args.set)
    return config


def _collection(args):
    return resolve(getattr(args, "collection", None))


def cmd_configs(args) -> None:
    files = sorted(CONFIG_DIR.glob("*.yaml")) if CONFIG_DIR.exists() else []
    if not files:
        print(f"No configs in {CONFIG_DIR}/")
        return
    print(f"Configs in {CONFIG_DIR}/:")
    for f in files:
        print(f"  {f.stem}")


def cmd_collections(args) -> None:
    names = list_collections()
    active = resolve(getattr(args, "collection", None)).name
    if not names:
        print("No collections yet. Extract papers into collections/<name>/extracted/.")
        return
    print("Collections (* = active default):")
    for n in names:
        print(f"  {'*' if n == active else ' '} {n}")


def cmd_show(args) -> None:
    config = _resolve(args)
    print(f"config: {config.name}")
    print(f"hash:        {config.hash()}")
    print(f"chunk_hash:  {config.chunk_hash()}  (embed cache is content-addressed)")
    print(json.dumps(config.fingerprint(), indent=2, default=str))


def cmd_chunk(args) -> None:
    config = _resolve(args)
    chunks = build_chunks(config, _collection(args))

    by_type = Counter(t for c in chunks for t in c.types)
    toks = sorted(est_tokens(c.text) for c in chunks)
    n = len(chunks)
    med = toks[n // 2] if n else 0
    papers = len({c.paper_id for c in chunks})

    print(f"config: {config.name}  (chunk_hash {config.chunk_hash()})")
    print(f"chunks: {n} across {papers} paper(s)")
    print(f"  block types covered: " + "  ".join(f"{k}={v}" for k, v in sorted(by_type.items())))
    if n:
        print(f"  est tokens/chunk: min={toks[0]} median={med} max={toks[-1]}")
    print(f"  dump at: {chunks_path(config, _collection(args))}")

    print("\nSample chunks:")
    for c in chunks[: args.sample]:
        head = c.text.replace("\n", " ")[:110]
        print(f"  [{'/'.join(c.types)}] {c.paper_id[:18]} p{c.pages or '-'} "
              f"sec={c.section!r}: {head}")


def cmd_index(args) -> None:
    config = _resolve(args)
    from .embed import content_key
    chunks, bm25, vector = build_indexes(config, _collection(args))
    by_id = {c.id: c for c in chunks}
    key = content_key(chunks, config.embedder, config.embed_model)
    print(f"config: {config.name}")
    print(f"  bm25:   {len(bm25.ids)} docs")
    print(f"  vector: {vector.M.shape[0]} vectors, dim {vector.M.shape[1]}  "
          f"(embed content-key {key})")

    if args.probe:
        for name, idx in (("BM25", bm25), ("VECTOR", vector)):
            print(f"\n{name} top-{args.k} for {args.probe!r}:")
            for cid, score in idx.query(args.probe, args.k):
                c = by_id[cid]
                head = c.raw_text.replace("\n", " ")[:80]
                print(f"  {score:7.3f}  [{'/'.join(c.types)}] "
                      f"{c.paper_id[:16]} sec={c.section!r}: {head}")


def cmd_query(args) -> None:
    from .retrieve import HybridRetriever

    config = _resolve(args)
    retriever = HybridRetriever.build(config, _collection(args))
    results = retriever.search(args.query)

    print(f"\nconfig: {config.name}  "
          f"(rrf_k={config.rrf_k}, weights bm25={config.bm25_weight}/vec={config.vector_weight}, "
          f"top_k={config.final_top_k})")
    print(f"query: {args.query!r}\n")
    for i, r in enumerate(results, start=1):
        c = r.chunk
        b = f"#{r.bm25_rank}" if r.bm25_rank else "—"
        v = f"#{r.vector_rank}" if r.vector_rank else "—"
        head = r.chunk.raw_text.replace("\n", " ")[:78]
        loc = f"{c.paper_id[:16]} p{c.pages or '-'} §{c.section or '?'}"
        print(f"{i:2} {r.score:.4f}  [{'/'.join(c.types)}] (bm25 {b}, vec {v})")
        print(f"      {loc}")
        print(f"      {head}")


def cmd_gen_eval(args) -> None:
    from .eval import generate_goldset
    generate_goldset(_collection(args), n=args.n, seed=args.seed, force=args.force)


def cmd_eval(args) -> None:
    from .eval import score
    coll = _collection(args)
    config = _resolve(args)
    out = score(config, coll)
    print(f"config: {out['config']}  (collection {coll.name}, hash {out['hash']}, "
          f"{out['n_queries']} queries)")
    print(f"  content_key: {out['content_key']}  at {out['evaluated_at']}")
    print("  " + "  ".join(f"{k}={v}" for k, v in out["metrics"].items()))
    print("  by source type (recall@5 / mrr):")
    for t, m in sorted(out["by_type"].items()):
        print(f"    {t:9} recall@5={m['recall@5']}  mrr={m['mrr']}")
    print(f"  saved {coll.runs / out['hash'] / 'metrics.json'}")


def cmd_compare(args) -> None:
    from .eval import leaderboard
    coll = _collection(args)
    rows = leaderboard(coll)
    if not rows:
        print(f"No scored configs yet for collection {coll.name!r} (run `eval <config>`).")
        return
    print(f"collection: {coll.name}")
    cols = ["recall@1", "recall@5", "recall@10", "mrr", "ndcg@10"]
    print(f"{'config':18} {'hash':12} {'content':10} " + " ".join(f"{c:>10}" for c in cols))
    for r in rows:
        m = r["metrics"]
        ck = (r.get("content_key") or "")[:8] or "-"
        print(f"{r['config'][:18]:18} {r['hash']:12} {ck:10} "
              + " ".join(f"{m.get(c, 0):>10.4f}" for c in cols))


def main() -> None:
    parser = argparse.ArgumentParser(prog="paperrag")
    sub = parser.add_subparsers(dest="cmd", required=True)

    def add_collection_arg(sp):
        sp.add_argument("-c", "--collection", default=None,
                        help="collection name under collections/ "
                             "(default: $PAPERRAG_COLLECTION or arxiv-rag)")

    p = sub.add_parser("configs", help="list available experiment configs")
    p.set_defaults(func=cmd_configs)

    p = sub.add_parser("collections", help="list available paper collections")
    add_collection_arg(p)
    p.set_defaults(func=cmd_collections)

    def add_config_args(sp):
        sp.add_argument("config", help="config name or path to a yaml")
        sp.add_argument("--set", action="append", default=[],
                        metavar="key=value", help="override a config field (repeatable)")

    p = sub.add_parser("show", help="print a resolved config + its hashes")
    add_config_args(p)
    p.set_defaults(func=cmd_show)

    p = sub.add_parser("chunk", help="build chunks for a config (always fresh)")
    add_config_args(p)
    add_collection_arg(p)
    p.add_argument("--sample", type=int, default=6, help="sample chunks to print")
    p.set_defaults(func=cmd_chunk)

    p = sub.add_parser("index", help="build BM25 + vector indexes; optionally probe them")
    add_config_args(p)
    add_collection_arg(p)
    p.add_argument("--probe", help="run a query and show each retriever's top-k")
    p.add_argument("--k", type=int, default=5, help="top-k for --probe")
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("query", help="hybrid BM25+vector search fused with RRF")
    add_config_args(p)
    add_collection_arg(p)
    p.add_argument("query", help="the search query")
    p.set_defaults(func=cmd_query)

    p = sub.add_parser("gen-eval", help="generate the synthetic gold question set (Claude)")
    add_collection_arg(p)
    p.add_argument("--n", type=int, default=50, help="number of questions")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--force", action="store_true", help="regenerate even if it exists")
    p.set_defaults(func=cmd_gen_eval)

    p = sub.add_parser("eval", help="score a config against the gold set")
    add_config_args(p)
    add_collection_arg(p)
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("compare", help="leaderboard across all scored configs")
    add_collection_arg(p)
    p.set_defaults(func=cmd_compare)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
