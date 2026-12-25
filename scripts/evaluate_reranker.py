"""Compare RRF ranking with RRF + Cross-Encoder reranking."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from app.config import settings
from app.rag.factory import (\n    close_hierarchical_hybrid_retriever,\n    close_hybrid_retriever,\n    get_hierarchical_hybrid_retriever,\n    get_hybrid_retriever,\n    get_reranker,\n)
from app.rag.reranker import RerankingRetriever
from eval.retrieval.metrics import aggregate_metrics, ndcg_at_k, retrieval_metrics
from scripts.evaluate_retrieval import load_dataset


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower, upper = int(position), min(int(position) + 1, len(ordered) - 1)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def _evaluate_rows(dataset: list[dict], rows: list[list[dict]], top_ks: list[int]) -> dict:
    positives = [
        (sample, retrieved)
        for sample, retrieved in zip(dataset, rows, strict=True)
        if sample["answerable"]
    ]
    metrics = {}
    for k in top_ks:
        metrics[str(k)] = {
            **aggregate_metrics([
                retrieval_metrics(retrieved, sample["relevant_items"], k)
                for sample, retrieved in positives
            ]),
            "ndcg": (
                sum(
                    ndcg_at_k(retrieved, sample["relevant_items"], k)
                    for sample, retrieved in positives
                ) / len(positives)
                if positives else 0.0
            ),
        }
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare the same RRF candidate pool before and after Cross-Encoder reranking."
    )
    parser.add_argument("--dataset", type=Path, default=Path("eval/datasets/rag_qa_expanded.jsonl"))
    parser.add_argument("--retrieval-path", choices=["hierarchical", "flat"], default="hierarchical")\n    parser.add_argument("--top-k", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--candidate-multiplier", type=int, default=None)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("eval/reports/reranker_comparison.json"))
    parser.add_argument("--markdown-output", type=Path, default=Path("eval/reports/reranker_comparison.md"))
    args = parser.parse_args()

    if not args.top_k or any(k <= 0 for k in args.top_k):
        raise ValueError("所有 top-k 值都必须是正整数")
    if args.repeats <= 0:
        raise ValueError("--repeats 必须是正整数")
    multiplier = (
        settings.reranker_candidate_multiplier
        if args.candidate_multiplier is None
        else args.candidate_multiplier
    )
    if multiplier <= 0:
        raise ValueError("--candidate-multiplier 必须是正整数")

    dataset = load_dataset(args.dataset)
    if args.retrieval_path == "hierarchical":
        base = get_hierarchical_hybrid_retriever()
        close_retriever = close_hierarchical_hybrid_retriever
        dense_collection = settings.milvus_hierarchical_collection_name
        sparse_collection = settings.milvus_hierarchical_sparse_collection_name
    else:
        base = get_hybrid_retriever()
        close_retriever = close_hybrid_retriever
        dense_collection = settings.milvus_collection_name
        sparse_collection = settings.milvus_sparse_collection_name
    reranked = RerankingRetriever(base, get_reranker(), candidate_multiplier=multiplier)
    max_k = max(args.top_k)

    # Warm every query in both paths before timing so the L1 query-embedding
    # cache does not systematically favor the second path in each measured pair.
    for sample in dataset:
        base.retrieve(
            sample["query"], top_k=max_k * multiplier, min_score=None
        )
        reranked.retrieve(
            sample["query"], top_k=max_k, min_score=None
        )

    measured: dict[str, list[list[float]]] = {"rrf": [], "reranked": []}
    final_rows: dict[str, list[list[dict]]] = {"rrf": [], "reranked": []}
    try:
        for _ in range(args.repeats):
            round_latencies = {"rrf": [], "reranked": []}
            round_rows = {"rrf": [], "reranked": []}
            for sample in dataset:
                started = perf_counter()
                baseline = base.retrieve(
                    sample["query"], top_k=max_k * multiplier, min_score=None
                )
                round_latencies["rrf"].append((perf_counter() - started) * 1000)
                round_rows["rrf"].append([
                    candidate.to_legacy_dict()
                    for candidate in baseline.candidates[:max_k]
                ])

                started = perf_counter()
                rerank_result = reranked.retrieve(
                    sample["query"], top_k=max_k, min_score=None
                )
                round_latencies["reranked"].append((perf_counter() - started) * 1000)
                round_rows["reranked"].append([
                    candidate.to_legacy_dict()
                    for candidate in rerank_result.candidates
                ])
            for mode in measured:
                measured[mode].append(round_latencies[mode])
                final_rows[mode] = round_rows[mode]
    finally:
        # The factory owns the cached retriever lifecycle.
        close_retriever()

    results = {}
    for mode in ("rrf", "reranked"):
        latency_samples = [
            value for round_values in measured[mode] for value in round_values
        ]
        results[mode] = {
            "metrics": _evaluate_rows(dataset, final_rows[mode], args.top_k),
            "latency": {
                "count": len(latency_samples),
                "mean_ms": statistics.fmean(latency_samples),
                "p50_ms": _percentile(latency_samples, 0.50),
                "p95_ms": _percentile(latency_samples, 0.95),
                "repeats": args.repeats,
            },
            "per_query": [
                {
                    "id": sample["id"],
                    "answerable": sample["answerable"],
                    "top1": (
                        final_rows[mode][index][0].get("source")
                        if final_rows[mode][index] else None
                    ),
                    "retrieved": [
                        {
                            "chunk_id": row.get("chunk_id"),
                            "rank": row.get("rank"),
                            "retrieval_rank": row.get("retrieval_rank"),
                            "rrf_score": row.get("rrf_score"),
                            "rerank_score": row.get("rerank_score"),
                            "source": row.get("source"),
                            "section": row.get("section"),
                        }
                        for row in final_rows[mode][index]
                    ],
                }
                for index, sample in enumerate(dataset)
            ],
        }

    report = {
        "experiment": "rrf-vs-cross-encoder-reranker",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "path": args.dataset.as_posix(),
            "sha256": _sha256(args.dataset),
            "query_count": len(dataset),
            "positive_count": sum(bool(item["answerable"]) for item in dataset),
            "negative_count": sum(not item["answerable"] for item in dataset),
        },
        "configuration": {
            "retrieval_path": args.retrieval_path,
            "dense_collection": dense_collection,
            "sparse_collection": sparse_collection,
            "reranker_model": settings.reranker_model,
            "candidate_multiplier": multiplier,
            "top_k": args.top_k,
            "repeats": args.repeats,
            "rrf_k": settings.hybrid_rrf_k,
            "dense_backend": settings.vector_store_backend,
        },
        "results": results,
    }
    report["delta_reranked_minus_rrf"] = {
        str(k): {
            metric: results["reranked"]["metrics"][str(k)][metric]
            - results["rrf"]["metrics"][str(k)][metric]
            for metric in ("precision", "recall", "mrr", "ndcg")
        }
        for k in args.top_k
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# RRF vs Cross-Encoder Reranker",
        "",
        f"- Dataset: `{args.dataset}` ({len(dataset)} queries)",
        f"- Model: `{settings.reranker_model}`",
        f"- Candidate multiplier: {multiplier}",
        "",
        "| Mode | K | Precision@K | Recall@K | MRR | nDCG@K | P50 ms | P95 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, result in results.items():
        for k, metric in result["metrics"].items():
            lines.append(
                f"| {mode} | {k} | {metric['precision']:.4f} | {metric['recall']:.4f} "
                f"| {metric['mrr']:.4f} | {metric['ndcg']:.4f} "
                f"| {result['latency']['p50_ms']:.2f} | {result['latency']['p95_ms']:.2f} |"
            )
    lines += [
        "",
        "## Delta (reranked - RRF)",
        "",
        json.dumps(report["delta_reranked_minus_rrf"], ensure_ascii=False, indent=2),
        "",
        "> Retrieval latency includes Dense, BM25, RRF and Cross-Encoder scoring; it excludes LLM generation. All dataset queries are pre-warmed in both paths.",
        "> The first warm-up request is excluded. Metrics are macro-averaged over answerable queries only.",
        "> This script records the measured result; it does not assume reranking improves every dataset.",
    ]
    args.markdown_output.write_text("\n".join(lines), encoding="utf-8")
    print(f"JSON 报告：{args.output}")
    print(f"Markdown 报告：{args.markdown_output}")


if __name__ == "__main__":
    main()
