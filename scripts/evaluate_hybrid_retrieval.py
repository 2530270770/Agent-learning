"""Compare Dense, Sparse BM25, and Hybrid RRF on one fixed dataset."""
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
from app.rag.factory import (
    close_hybrid_retriever,
    get_dense_retriever,
    get_hybrid_retriever,
    get_sparse_retriever,
)
from eval.retrieval.metrics import aggregate_metrics, retrieval_metrics
from scripts.evaluate_retrieval import load_dataset


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def percentile(values: list[float], fraction: float):
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * fraction
    lo, hi = int(pos), int(pos + 0.999999999)
    return ordered[lo] if lo == hi else ordered[lo] * (hi - pos) + ordered[hi] * (pos - lo)


def summarize(values: list[float]) -> dict:
    return {
        "count": len(values),
        "min": min(values) if values else None,
        "median": percentile(values, 0.5),
        "p95": percentile(values, 0.95),
        "max": max(values) if values else None,
        "mean": statistics.fmean(values) if values else None,
    }


def summarize_candidate_counts(rows: list[dict]) -> dict:
    """Summarize branch counts and overlap only where both branches exist."""
    keys = ("dense_candidate_count", "sparse_candidate_count", "unique_candidate_count")
    summary = {}
    for key in keys:
        values = [int(row.get(key, 0)) for row in rows]
        summary[key] = {
            "mean": statistics.fmean(values) if values else 0.0,
            "min": min(values) if values else 0,
            "max": max(values) if values else 0,
        }

    overlaps = [row.get("overlap_count") for row in rows if row.get("overlap_count") is not None]
    summary["overlap_count"] = {
        "count": len(overlaps),
        "mean": statistics.fmean(overlaps) if overlaps else None,
        "min": min(overlaps) if overlaps else None,
        "max": max(overlaps) if overlaps else None,
    }
    overlap_ratios = [
        row["overlap_count"] / (row["dense_candidate_count"] + row["sparse_candidate_count"])
        for row in rows
        if row.get("overlap_count") is not None
        and row["dense_candidate_count"] + row["sparse_candidate_count"] > 0
    ]
    summary["mean_overlap_ratio"] = (
        statistics.fmean(overlap_ratios) if overlap_ratios else None
    )
    return summary


def candidate_counts_for_result(mode: str, result) -> dict:
    """Return mode-correct candidate statistics for one retrieval result."""
    returned_count = len(result.candidates)
    if mode == "dense":
        return {
            "dense_candidate_count": returned_count,
            "sparse_candidate_count": 0,
            "unique_candidate_count": returned_count,
            "overlap_count": None,
        }
    if mode == "sparse":
        return {
            "dense_candidate_count": 0,
            "sparse_candidate_count": returned_count,
            "unique_candidate_count": returned_count,
            "overlap_count": None,
        }
    if mode != "hybrid":
        raise ValueError("Unsupported retrieval mode: " + mode)

    params = result.trace.parameters
    dense_count = int(params.get("dense_candidate_count", 0))
    sparse_count = int(params.get("sparse_candidate_count", 0))
    unique_count = int(params.get("unique_candidate_count", result.trace.candidate_count))
    overlap_count = dense_count + sparse_count - unique_count
    if overlap_count < 0 or overlap_count > min(dense_count, sparse_count):
        raise ValueError(
            "Invalid Hybrid candidate statistics: "
            f"dense={dense_count}, sparse={sparse_count}, unique={unique_count}"
        )
    return {
        "dense_candidate_count": dense_count,
        "sparse_candidate_count": sparse_count,
        "unique_candidate_count": unique_count,
        "overlap_count": overlap_count,
    }


def corpus_fingerprint(root: Path) -> dict:
    if not root.is_dir():
        raise FileNotFoundError(f"知识库目录不存在：{root}")
    files = sorted(path for path in root.rglob("*") if path.is_file())
    entries = [{"path": p.as_posix(), "sha256": sha256_file(p)} for p in files]
    payload = json.dumps(entries, ensure_ascii=False, sort_keys=True).encode()
    return {"root": root.as_posix(), "file_count": len(entries),
            "sha256": hashlib.sha256(payload).hexdigest(), "files": entries}


def get_retriever(mode: str):
    return {
        "dense": get_dense_retriever,
        "sparse": get_sparse_retriever,
        "hybrid": get_hybrid_retriever,
    }[mode]()


def evaluate_mode(mode: str, dataset: list[dict], top_ks: list[int], *, repeats: int = 1) -> dict:
    retriever = get_retriever(mode)
    max_k = max(top_ks)
    retriever.retrieve(dataset[0]["query"], top_k=max_k, min_score=None)

    latency_rounds: list[list[float]] = []
    final_results: list[list[dict]] = []
    candidate_rows: list[dict] = []
    for _ in range(repeats):
        round_results, round_latencies = [], []
        round_candidate_rows = []
        for sample in dataset:
            started = perf_counter()
            result = retriever.retrieve(sample["query"], top_k=max_k, min_score=None)
            round_latencies.append((perf_counter() - started) * 1000)
            round_results.append([candidate.to_legacy_dict() for candidate in result.candidates])
            round_candidate_rows.append(candidate_counts_for_result(mode, result))
        latency_rounds.append(round_latencies)
        final_results = round_results
        candidate_rows = round_candidate_rows

    latencies = [elapsed for round_values in latency_rounds for elapsed in round_values]
    positives = [(sample, rows) for sample, rows in zip(dataset, final_results) if sample["answerable"]]
    negatives = [rows for sample, rows in zip(dataset, final_results) if not sample["answerable"]]
    metrics = {
        str(k): aggregate_metrics([
            retrieval_metrics(rows, sample["relevant_items"], k)
            for sample, rows in positives
        ])
        for k in top_ks
    }

    negative_top1 = []
    for rows in negatives:
        if rows:
            score = rows[0].get("raw_score")
            if score is None:
                score = rows[0].get("rrf_score")
            if score is not None:
                negative_top1.append(float(score))

    per_query = []
    for index, (sample, rows, candidate_counts) in enumerate(zip(dataset, final_results, candidate_rows)):
        query_latencies = [round_values[index] for round_values in latency_rounds]
        first = rows[0] if rows else None
        per_query.append({
            "id": sample["id"], "query": sample["query"],
            "answerable": sample["answerable"],
            "latency_ms_median": round(percentile(query_latencies, 0.5), 4),
            **candidate_counts,
            "retrieved": [{
                "rank": row["rank"], "source": row.get("source"),
                "section": row.get("section"), "raw_score": row.get("raw_score"),
                "rrf_score": row.get("rrf_score"), "dense_rank": row.get("dense_rank"),
                "sparse_rank": row.get("sparse_rank"),
                "score": row.get("raw_score") if row.get("raw_score") is not None else row.get("rrf_score"),
            } for row in rows],
            "top1": (
                f"{first.get('source')} :: {first.get('section') or ''}"
                if first else None
            ),
        })

    return {
        "metrics": metrics,
        "latency": {
            "count": len(latencies), "repeats": repeats,
            "mean_ms": statistics.fmean(latencies),
            "p50_ms": percentile(latencies, 0.5),
            "p95_ms": percentile(latencies, 0.95),
            "max_ms": max(latencies),
            "per_query_median": summarize([
                percentile([round_values[i] for round_values in latency_rounds], 0.5)
                for i in range(len(dataset))
            ]),
        },
        "candidate_pool": summarize_candidate_counts(candidate_rows),
        "negative_top1_score": summarize(negative_top1),
        "per_query": per_query,
    }


def compare_dense_hybrid(results: dict, top_ks: list[int]) -> dict:
    if "dense" not in results or "hybrid" not in results:
        return {}
    comparison = {}
    for k in top_ks:
        key = str(k)
        comparison[key] = {}
        for metric in ("precision", "precision_returned", "recall", "mrr"):
            dense = results["dense"]["metrics"][key][metric]
            hybrid = results["hybrid"]["metrics"][key][metric]
            delta = hybrid - dense
            comparison[key][metric] = {
                "dense": dense, "hybrid": hybrid, "absolute_delta": delta,
                "relative_improvement_percent": delta / abs(dense) * 100 if dense else None,
            }
    return comparison


def markdown_report(report: dict) -> str:
    lines = [
        "# Hybrid Retrieval Evaluation", "",
        f"- Dataset: `{report['dataset']['path']}` (SHA256 `{report['dataset']['sha256']}`)",
        f"- Queries: {report['dataset']['query_count']} (positive {report['dataset']['positive_count']} / negative {report['dataset']['negative_count']})",
        f"- Corpus: `{report['corpus']['root']}` ({report['corpus']['file_count']} files; SHA256 `{report['corpus']['sha256']}`)",
        f"- Dense backend: `{report['configuration']['dense_backend']}`",
        f"- Dense collection: `{report['configuration']['dense_collection']}`",
        f"- Sparse collection: `{report['configuration']['sparse_collection']}`",
        f"- Embedding: `{report['configuration']['embedding_model']}` ({report['configuration']['embedding_dimension']} dims)",
        f"- Top-K: `{report['configuration']['top_k']}`; repeats: `{report['configuration']['repeats']}`", "",
        "## Retrieval quality and latency", "",
        "| Mode | K | Precision@K | Precision@Returned | Recall@K | MRR | P50 ms | P95 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, result in report["results"].items():
        for k, metric in result["metrics"].items():
            lines.append(
                f"| {mode} | {k} | {metric['precision']:.4f} | {metric['precision_returned']:.4f} | "
                f"{metric['recall']:.4f} | {metric['mrr']:.4f} | "
                f"{result['latency']['p50_ms']:.2f} | {result['latency']['p95_ms']:.2f} |"
            )
    lines += ["", "## Hybrid candidate-pool statistics", "",
              "| Metric | Mean | Min | Max |",
              "|---|---:|---:|---:|"]
    if "hybrid" in report["results"]:
        pool = report["results"]["hybrid"]["candidate_pool"]
        for key, label in (
            ("dense_candidate_count", "Dense candidates"),
            ("sparse_candidate_count", "Sparse candidates"),
            ("unique_candidate_count", "Unique RRF union"),
            ("overlap_count", "Dense/Sparse overlap"),
        ):
            row = pool[key]
            lines.append(f"| {label} | {row['mean']:.2f} | {row['min']} | {row['max']} |")
        lines.append(f"| Mean overlap ratio | {pool['mean_overlap_ratio']:.4f} | - | - |")
    lines += ["", "## Hybrid vs Dense", "",
              "| K | Metric | Dense | Hybrid | Absolute delta | Relative change |",
              "|---:|---|---:|---:|---:|---:|"]
    for k, metrics in report["dense_vs_hybrid"].items():
        for name, value in metrics.items():
            relative = value["relative_improvement_percent"]
            rel = f"{relative:+.2f}%" if relative is not None else "N/A (Dense=0)"
            lines.append(
                f"| {k} | {name} | {value['dense']:.4f} | {value['hybrid']:.4f} | "
                f"{value['absolute_delta']:+.4f} | {rel} |"
            )
    lines += [
        "", "## Interpretation and limitations", "",
        "- Dense and BM25 candidate counts are the post-retriever, pre-RRF candidate counts; unique count is the deduplicated union before final Top-K clipping.",
        "- Overlap count = Dense count + Sparse count - unique union count. Overlap ratio divides this by the sum of both branch counts.",
        "- Latency includes retrieval calls (embedding, Milvus query and RRF), excludes LLM generation and the single warm-up call. P50/P95 pool all measured query-round samples.",
        "- Quality metrics use the final measured round; repeated rounds are for latency stability, not extra independent labeled samples.",
        "- No shared min_score is applied: dense and BM25 score scales differ. RRF is rank-derived, not a probability.",
        "- This ranking-only experiment does not report FPR; calibrate an abstention threshold on a validation set before reporting FPR.",
        "- Dataset and corpus fingerprints are recorded. Conclusions apply only to the recorded corpus and labeled query set.",
        "", "## Configuration", "",
        "```json", json.dumps(report["configuration"], ensure_ascii=False, indent=2), "```",
        "", "## Per-query evidence", "",
    ]
    for mode, result in report["results"].items():
        lines += [f"### {mode}", ""]
        for row in result["per_query"]:
            lines.append(
                f"- `{row['id']}` answerable={row['answerable']} "
                f"median_latency={row['latency_ms_median']:.2f}ms "
                f"dense={row['dense_candidate_count']} sparse={row['sparse_candidate_count']} "
                f"unique={row['unique_candidate_count']} top1={row['top1'] or '(no result)'}"
            )
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Compare Dense, BM25 Sparse and Hybrid RRF retrieval.")
    parser.add_argument("--dataset", type=Path, default=Path("eval/datasets/rag_qa.jsonl"))
    parser.add_argument("--corpus", type=Path, default=Path("data/raw/knowledge"))
    parser.add_argument("--top-k", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--modes", nargs="+", choices=["dense", "sparse", "hybrid"], default=["dense", "sparse", "hybrid"])
    parser.add_argument("--repeats", type=int, default=3, help="Measured passes per query; latency samples are pooled.")
    parser.add_argument("--hybrid-candidate-multiplier", type=int, default=None)
    parser.add_argument("--output", type=Path, default=Path("eval/reports/hybrid_retrieval_comparison.json"))
    parser.add_argument("--markdown-output", type=Path, default=Path("eval/reports/hybrid_retrieval_comparison.md"))
    args = parser.parse_args()

    if not args.top_k or any(k <= 0 for k in args.top_k):
        raise ValueError("所有 top-k 值都必须是正整数")
    if args.repeats <= 0:
        raise ValueError("--repeats 必须是正整数")
    if len(set(args.modes)) != len(args.modes):
        raise ValueError("--modes 不能重复")
    if args.hybrid_candidate_multiplier is not None:
        if args.hybrid_candidate_multiplier < 1:
            raise ValueError("--hybrid-candidate-multiplier 必须大于等于 1")
        settings.hybrid_candidate_multiplier = args.hybrid_candidate_multiplier
    if any(mode in args.modes for mode in ("sparse", "hybrid")) and settings.vector_store_backend.lower() != "milvus":
        raise ValueError("Sparse/Hybrid Evaluation 需要 VECTOR_STORE_BACKEND=milvus")
    dataset = load_dataset(args.dataset)
    positives = [row for row in dataset if row["answerable"]]
    if not positives:
        raise ValueError("数据集至少需要一个正样本")
    corpus = corpus_fingerprint(args.corpus)

    results = {}
    try:
        for mode in args.modes:
            print(f"Evaluating {mode} ({args.repeats} measured rounds)...")
            results[mode] = evaluate_mode(mode, dataset, args.top_k, repeats=args.repeats)
            largest_k = str(max(args.top_k))
            print(
                f"  Recall@{largest_k}={results[mode]['metrics'][largest_k]['recall']:.4f}; "
                f"P50={results[mode]['latency']['p50_ms']:.2f}ms; "
                f"P95={results[mode]['latency']['p95_ms']:.2f}ms"
            )
    finally:
        close_hybrid_retriever()

    def version(name):
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return None

    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None

    report = {
        "experiment": "dense-sparse-hybrid-rrf-v2",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(), "numpy": version("numpy"),
            "sentence_transformers": version("sentence-transformers"),
            "pymilvus": version("pymilvus"), "git_commit": commit,
        },
        "dataset": {
            "path": args.dataset.as_posix(), "sha256": sha256_file(args.dataset),
            "query_count": len(dataset), "positive_count": len(positives),
            "negative_count": len(dataset) - len(positives),
        },
        "corpus": corpus,
        "configuration": {
            "dense_backend": settings.vector_store_backend,
            "dense_collection": settings.milvus_collection_name,
            "sparse_collection": settings.milvus_sparse_collection_name,
            "embedding_model": "BAAI/bge-small-zh-v1.5",
            "embedding_dimension": settings.embedding_dimension,
            "dense_metric": settings.milvus_metric_type,
            "top_k": args.top_k, "modes": args.modes,
            "min_score": None,
            "hybrid_candidate_multiplier": settings.hybrid_candidate_multiplier,
            "hybrid_rrf_k": settings.hybrid_rrf_k,
            "warmup_per_mode": 1, "repeats": args.repeats,
        },
        "results": results,
        "dense_vs_hybrid": compare_dense_hybrid(results, args.top_k),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    args.markdown_output.write_text(markdown_report(report), encoding="utf-8")
    print(f"JSON: {args.output}")
    print(f"Markdown: {args.markdown_output}")


if __name__ == "__main__":
    main()
