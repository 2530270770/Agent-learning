"""Controlled Hybrid candidate-pool benchmark for multipliers 1/2/3."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from app.config import settings
from app.rag.factory import (
    close_hybrid_retriever,
    get_dense_retriever,
    get_hybrid_retriever,
)
from scripts.evaluate_hybrid_retrieval import evaluate_mode, sha256_file
from scripts.evaluate_retrieval import load_dataset


def fingerprint_corpus(root: Path) -> dict:
    files = sorted(p for p in root.rglob("*") if p.is_file())
    entries = [{"path": p.as_posix(), "sha256": sha256_file(p)} for p in files]
    payload = json.dumps(entries, ensure_ascii=False, sort_keys=True).encode()
    return {"root": root.as_posix(), "file_count": len(files),
            "sha256": hashlib.sha256(payload).hexdigest()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("eval/datasets/rag_qa_expanded.jsonl"))
    parser.add_argument("--corpus", type=Path, default=Path("data/raw/knowledge"))
    parser.add_argument("--top-k", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--multipliers", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--repeats", type=int, default=3, help="Measured passes per query for stable latency percentiles.")
    parser.add_argument("--output", type=Path, default=Path("eval/reports/hybrid_candidate_benchmark.json"))
    parser.add_argument("--markdown-output", type=Path, default=Path("eval/reports/hybrid_candidate_benchmark.md"))
    args = parser.parse_args()

    if settings.vector_store_backend.lower() != "milvus":
        raise ValueError("Hybrid candidate benchmark 需要 VECTOR_STORE_BACKEND=milvus")
    if not args.top_k or any(k <= 0 for k in args.top_k):
        raise ValueError("--top-k 必须全部为正整数")
    if not args.multipliers or any(m <= 0 for m in args.multipliers):
        raise ValueError("--multipliers 必须全部为正整数")
    if len(set(args.multipliers)) != len(args.multipliers):
        raise ValueError("--multipliers 不能重复")
    if args.repeats <= 0:
        raise ValueError("--repeats 必须是正整数")
    dataset = load_dataset(args.dataset)
    if not dataset or not any(row["answerable"] for row in dataset):
        raise ValueError("Dataset 必须包含 Query 和至少一个正样本")
    if not args.corpus.is_dir():
        raise FileNotFoundError(f"知识库目录不存在：{args.corpus}")

    retriever = get_hybrid_retriever()
    dense = get_dense_retriever()
    embedding_model = dense.embedding_model
    results = {}
    try:
        for multiplier in args.multipliers:
            retriever.candidate_multiplier = multiplier
            # Candidate-pool comparison measures steady-state retrieval latency.
            # The separate cache benchmark owns cold-vs-warm comparisons.
            embedding_model.clear_query_cache(reset_stats=True)
            for sample in dataset:
                embedding_model.encode_query(sample["query"])
            print(f"Evaluating candidate_multiplier={multiplier} ({args.repeats} rounds)...")
            result = evaluate_mode("hybrid", dataset, args.top_k, repeats=args.repeats)
            result["query_embedding_cache"] = embedding_model.query_cache_info()
            results[str(multiplier)] = result
            k = str(max(args.top_k))
            pool = result["candidate_pool"]
            print(
                f"  Recall@{k}={result['metrics'][k]['recall']:.4f}; "
                f"MRR={result['metrics'][k]['mrr']:.4f}; "
                f"P50={result['latency']['p50_ms']:.2f}ms; "
                f"P95={result['latency']['p95_ms']:.2f}ms; "
                f"Dense/Sparse/Unique="
                f"{pool['dense_candidate_count']['mean']:.1f}/"
                f"{pool['sparse_candidate_count']['mean']:.1f}/"
                f"{pool['unique_candidate_count']['mean']:.1f}"
            )
    finally:
        close_hybrid_retriever()

    baseline_key = "2" if "2" in results else str(args.multipliers[0])
    baseline = results[baseline_key]
    comparison = {}
    for multiplier, result in results.items():
        comparison[multiplier] = {}
        for k in args.top_k:
            key = str(k)
            comparison[multiplier][key] = {}
            for metric in ("precision", "precision_returned", "recall", "mrr"):
                current = result["metrics"][key][metric]
                reference = baseline["metrics"][key][metric]
                comparison[multiplier][key][metric] = {
                    "value": current, "baseline_multiplier": int(baseline_key),
                    "baseline_value": reference, "absolute_delta": current - reference,
                }
        comparison[multiplier]["latency"] = {
            "p50_ms": result["latency"]["p50_ms"],
            "p95_ms": result["latency"]["p95_ms"],
            "p50_delta_ms": result["latency"]["p50_ms"] - baseline["latency"]["p50_ms"],
            "p95_delta_ms": result["latency"]["p95_ms"] - baseline["latency"]["p95_ms"],
        }

    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                         stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    corpus = fingerprint_corpus(args.corpus)
    report = {
        "experiment": "hybrid-candidate-multiplier-v2",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "environment": {"python": platform.python_version(), "git_commit": commit},
        "dataset": {"path": args.dataset.as_posix(), "sha256": sha256_file(args.dataset),
                    "query_count": len(dataset),
                    "positive_count": sum(bool(x["answerable"]) for x in dataset),
                    "negative_count": sum(not bool(x["answerable"]) for x in dataset)},
        "corpus": corpus,
        "configuration": {
            "backend": settings.vector_store_backend,
            "dense_collection": settings.milvus_collection_name,
            "sparse_collection": settings.milvus_sparse_collection_name,
            "embedding_model": "BAAI/bge-small-zh-v1.5",
            "embedding_dimension": settings.embedding_dimension,
            "dense_metric": settings.milvus_metric_type,
            "top_k": args.top_k, "multipliers": args.multipliers,
            "repeats": args.repeats, "rrf_k": settings.hybrid_rrf_k,
            "cache_enabled": settings.query_embedding_cache_enabled,
            "cache_size": settings.query_embedding_cache_size,
            "cache_policy": "clear and preload all dataset queries before each multiplier; all measured passes warm",
        },
        "baseline_multiplier": int(baseline_key), "results": results,
        "comparison": comparison,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# Hybrid Candidate Multiplier Benchmark", "",
        f"- Dataset: {args.dataset} ({len(dataset)} queries; SHA256 {report['dataset']['sha256']})",
        f"- Corpus: {corpus['file_count']} files; SHA256 {corpus['sha256']}",
        f"- Top-K: {args.top_k}; RRF k: {settings.hybrid_rrf_k}; repeats: {args.repeats}",
        f"- Baseline: multiplier {baseline_key}",
        "- Cache is cleared and all dataset queries are preloaded before each multiplier; measured latency is steady-state warm-cache latency.",
        "", "## Quality, latency and candidate pool", "",
        "| Multiplier | K | Precision@K | Recall@K | MRR | P50 ms | P95 ms | Dense n | Sparse n | Unique union | Overlap |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for multiplier, result in results.items():
        pool = result["candidate_pool"]
        for k, metric in result["metrics"].items():
            lines.append(
                f"| {multiplier} | {k} | {metric['precision']:.4f} | "
                f"{metric['recall']:.4f} | {metric['mrr']:.4f} | "
                f"{result['latency']['p50_ms']:.2f} | {result['latency']['p95_ms']:.2f} | "
                f"{pool['dense_candidate_count']['mean']:.2f} | "
                f"{pool['sparse_candidate_count']['mean']:.2f} | "
                f"{pool['unique_candidate_count']['mean']:.2f} | "
                f"{pool['overlap_count']['mean']:.2f} |"
            )
    lines += ["", "## Delta versus baseline", "",
              "| Multiplier | K | Recall delta | MRR delta | P50 delta ms | P95 delta ms |",
              "|---:|---:|---:|---:|---:|---:|"]
    for multiplier, result in comparison.items():
        for k, metrics in result.items():
            if k == "latency":
                continue
            lines.append(f"| {multiplier} | {k} | "
                         f"{metrics['recall']['absolute_delta']:+.4f} | "
                         f"{metrics['mrr']['absolute_delta']:+.4f} | "
                         f"{result['latency']['p50_delta_ms']:+.2f} | "
                         f"{result['latency']['p95_delta_ms']:+.2f} |")
    lines += ["", "## Interpretation", "",
              "- candidate_k = top_k * candidate_multiplier for each branch.",
              "- Dense/Sparse counts are the actual returned branch candidates; Unique union is after chunk_id deduplication and before final Top-K clipping.",
              "- Overlap = Dense count + Sparse count - Unique union.",
              "- Latency percentiles pool all measured query-round samples; quality metrics use the final round only.",
              "- Compare Recall/MRR with P50/P95 and candidate volume together.",
              "- Conclusions apply only to the recorded dataset and corpus fingerprints."]
    args.markdown_output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"JSON report: {args.output}")
    print(f"Markdown report: {args.markdown_output}")


if __name__ == "__main__":
    main()
