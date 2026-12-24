"""Isolate Query Embedding LRU cache effects from Hybrid Retrieval latency."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import statistics
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from app.config import settings
from app.knowledge.query_embedding_cache import QueryEmbeddingCache
from app.rag.factory import close_hybrid_retriever, get_dense_retriever, get_hybrid_retriever
from scripts.evaluate_hybrid_retrieval import percentile, sha256_file
from scripts.evaluate_retrieval import load_dataset


def measure_embedding(embedding_model, queries: list[str], *, repeats: int) -> dict:
    timings = []
    for _ in range(repeats):
        for query in queries:
            started = perf_counter()
            embedding_model.encode_query(query)
            timings.append((perf_counter() - started) * 1000)
    return {
        "latency": {
            "count": len(timings), "mean_ms": statistics.fmean(timings),
            "p50_ms": percentile(timings, 0.50),
            "p95_ms": percentile(timings, 0.95), "max_ms": max(timings),
        },
        "cache": embedding_model.query_cache_info(),
    }


def measure_retrieval(retriever, embedding_model, queries: list[str], *, repeats: int) -> dict:
    timings = []
    candidate_rows = []
    for _ in range(repeats):
        for query in queries:
            started = perf_counter()
            result = retriever.retrieve(query, top_k=5, min_score=None)
            timings.append((perf_counter() - started) * 1000)
            params = result.trace.parameters
            candidate_rows.append({
                "dense": int(params.get("dense_candidate_count", 0)),
                "sparse": int(params.get("sparse_candidate_count", 0)),
                "unique_union": int(params.get("unique_candidate_count", result.trace.candidate_count)),
            })
    return {
        "latency": {
            "count": len(timings), "mean_ms": statistics.fmean(timings),
            "p50_ms": percentile(timings, 0.50),
            "p95_ms": percentile(timings, 0.95), "max_ms": max(timings),
        },
        "candidate_pool_mean": {
            key: statistics.fmean(row[key] for row in candidate_rows)
            for key in ("dense", "sparse", "unique_union")
        },
        "cache": embedding_model.query_cache_info(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("eval/datasets/rag_qa_expanded.jsonl"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cache-size", type=int, default=None)
    parser.add_argument("--output", type=Path, default=Path("eval/reports/query_embedding_cache_benchmark.json"))
    parser.add_argument("--markdown-output", type=Path, default=Path("eval/reports/query_embedding_cache_benchmark.md"))
    args = parser.parse_args()

    if args.repeats <= 0:
        raise ValueError("--repeats 必须是正整数")
    if args.cache_size is not None and args.cache_size < 1:
        raise ValueError("--cache-size 必须是正整数")
    if settings.vector_store_backend.lower() != "milvus":
        raise ValueError("Cache + Hybrid Retrieval 实验需要 VECTOR_STORE_BACKEND=milvus")

    dataset = load_dataset(args.dataset)
    if not dataset:
        raise ValueError("Dataset 不能为空")
    queries = [row["query"] for row in dataset]
    unique_queries = list(dict.fromkeys(queries))
    configured_cache_size = settings.query_embedding_cache_size
    cache_size = (
        args.cache_size
        if args.cache_size is not None
        else (configured_cache_size if configured_cache_size > 0 else max(512, len(unique_queries)))
    )
    if cache_size < len(unique_queries):
        print(
            f"WARNING: cache size ({cache_size}) 小于 unique query 数 ({len(unique_queries)}); "
            "warm phase 可能发生 eviction，需结合 cache 统计解释。"
        )

    dense = get_dense_retriever()
    hybrid = get_hybrid_retriever()
    embedding_model = dense.embedding_model
    results = {"embedding_only": {}, "hybrid_retrieval": {}}
    try:
        # Warm SentenceTransformer runtime once outside every timed phase.
        embedding_model.query_cache = QueryEmbeddingCache(max_size=0)
        embedding_model.encode_query(queries[0])

        # Embedding-only: no Milvus calls, so this isolates SentenceTransformer
        # query encoding and the cache lookup/copy overhead.
        embedding_model.query_cache = QueryEmbeddingCache(max_size=0)
        results["embedding_only"]["cache_off"] = measure_embedding(
            embedding_model, queries, repeats=args.repeats
        )

        embedding_model.query_cache = QueryEmbeddingCache(max_size=cache_size)
        results["embedding_only"]["cache_on_cold"] = measure_embedding(
            embedding_model, queries, repeats=1
        )

        embedding_model.query_cache = QueryEmbeddingCache(max_size=cache_size)
        for query in unique_queries:
            embedding_model.encode_query(query)
        results["embedding_only"]["cache_on_warm"] = measure_embedding(
            embedding_model, queries, repeats=args.repeats
        )

        # Warm Milvus/client execution path once outside timed retrieval phases.
        embedding_model.query_cache = QueryEmbeddingCache(max_size=0)
        hybrid.retrieve(queries[0], top_k=5, min_score=None)

        # End-to-end retrieval: compare the same query sequence and candidate
        # settings. Warm phase preloads vectors outside the measured interval.
        embedding_model.query_cache = QueryEmbeddingCache(max_size=0)
        results["hybrid_retrieval"]["cache_off"] = measure_retrieval(
            hybrid, embedding_model, queries, repeats=args.repeats
        )

        embedding_model.query_cache = QueryEmbeddingCache(max_size=cache_size)
        results["hybrid_retrieval"]["cache_on_cold"] = measure_retrieval(
            hybrid, embedding_model, queries, repeats=1
        )

        embedding_model.query_cache = QueryEmbeddingCache(max_size=cache_size)
        for query in unique_queries:
            embedding_model.encode_query(query)
        results["hybrid_retrieval"]["cache_on_warm"] = measure_retrieval(
            hybrid, embedding_model, queries, repeats=args.repeats
        )
    finally:
        close_hybrid_retriever()

    off = results["embedding_only"]["cache_off"]["latency"]["p50_ms"]
    warm = results["embedding_only"]["cache_on_warm"]["latency"]["p50_ms"]
    retrieval_off = results["hybrid_retrieval"]["cache_off"]["latency"]["p50_ms"]
    retrieval_warm = results["hybrid_retrieval"]["cache_on_warm"]["latency"]["p50_ms"]
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None

    def version(package: str):
        try:
            return importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            return None

    report = {
        "experiment": "query-embedding-cache-isolation-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "numpy": version("numpy"),
            "sentence_transformers": version("sentence-transformers"),
            "pymilvus": version("pymilvus"),
            "git_commit": commit,
        },
        "dataset": {
            "path": args.dataset.as_posix(), "sha256": sha256_file(args.dataset),
            "query_count": len(queries), "unique_query_count": len(unique_queries),
            "duplicate_query_count": len(queries) - len(unique_queries),
        },
        "configuration": {
            "backend": settings.vector_store_backend,
            "embedding_model": "BAAI/bge-small-zh-v1.5",
            "cache_size": cache_size, "repeats": args.repeats,
            "retrieval_top_k": 5, "min_score": None,
            "warm_policy": "preload each unique query outside measured interval",
        },
        "results": results,
        "derived": {
            "embedding_warm_p50_reduction_percent": (
                (off - warm) / off * 100 if off else None
            ),
            "hybrid_warm_p50_reduction_percent": (
                (retrieval_off - retrieval_warm) / retrieval_off * 100
                if retrieval_off else None
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Query Embedding Cache Isolated Benchmark", "",
        f"- Dataset: `{args.dataset}` (SHA256 `{report['dataset']['sha256']}`)",
        f"- Queries: {len(queries)}; unique: {len(unique_queries)}; duplicates: {len(queries) - len(unique_queries)}",
        f"- Cache capacity: {cache_size}; measured repeats: {args.repeats}",
        "- Cold = first pass after empty cache; Warm = preload unique queries outside timing, then measure repeated passes.",
        "", "## Embedding-only latency", "",
        "| Mode | Samples | Mean ms | P50 ms | P95 ms | Hits | Misses | Evictions |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, row in results["embedding_only"].items():
        latency, cache = row["latency"], row["cache"]
        lines.append(
            f"| {mode} | {latency['count']} | {latency['mean_ms']:.3f} | "
            f"{latency['p50_ms']:.3f} | {latency['p95_ms']:.3f} | "
            f"{cache['hits']} | {cache['misses']} | {cache['evictions']} |"
        )
    lines += ["", "## End-to-end Hybrid Retrieval latency", "",
              "| Mode | Samples | Mean ms | P50 ms | P95 ms | Hits | Misses | Evictions |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for mode, row in results["hybrid_retrieval"].items():
        latency, cache = row["latency"], row["cache"]
        lines.append(
            f"| {mode} | {latency['count']} | {latency['mean_ms']:.3f} | "
            f"{latency['p50_ms']:.3f} | {latency['p95_ms']:.3f} | "
            f"{cache['hits']} | {cache['misses']} | {cache['evictions']} |"
        )
    lines += [
        "", "## Interpretation", "",
        f"- Embedding-only warm P50 reduction vs cache-off: {report['derived']['embedding_warm_p50_reduction_percent']!s}%.",
        f"- Hybrid retrieval warm P50 reduction vs cache-off: {report['derived']['hybrid_warm_p50_reduction_percent']!s}%.",
        "- Embedding-only measures vectorization plus cache overhead; end-to-end includes Dense/Sparse Milvus work and RRF.",
        "- Cache-off uses capacity 0. Cold and warm phases use the same bounded capacity; warm-up is excluded from timed warm samples.",
        "- If cache capacity is smaller than unique query count, evictions mean warm-cache results are not fully warm.",
        "- Compare P50/P95 and hit/miss/eviction counts; a cache hit does not imply the whole retrieval request is skipped.",
        "- Results are hardware, model, Milvus-load and dataset dependent; repeat on the target machine before drawing a performance conclusion.",
    ]
    args.markdown_output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"JSON report: {args.output}")
    print(f"Markdown report: {args.markdown_output}")


if __name__ == "__main__":
    main()
