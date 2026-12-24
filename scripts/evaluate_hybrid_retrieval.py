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
from app.rag.factory import close_hybrid_retriever, get_dense_retriever, get_hybrid_retriever, get_sparse_retriever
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
    }


def corpus_fingerprint(root: Path) -> dict:
    if not root.is_dir():
        raise FileNotFoundError(f"知识库目录不存在：{root}")
    files = sorted(path for path in root.rglob("*") if path.is_file())
    entries = [{"path": p.as_posix(), "sha256": sha256_file(p)} for p in files]
    payload = json.dumps(entries, ensure_ascii=False, sort_keys=True).encode()
    return {
        "root": root.as_posix(),
        "file_count": len(entries),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "files": entries,
    }


def get_retriever(mode: str):
    return {
        "dense": get_dense_retriever,
        "sparse": get_sparse_retriever,
        "hybrid": get_hybrid_retriever,
    }[mode]()


def evaluate_mode(mode: str, dataset: list[dict], top_ks: list[int]) -> dict:
    retriever = get_retriever(mode)
    max_k = max(top_ks)
    # Warm up model/client; do not include this call in latency statistics.
    retriever.retrieve(dataset[0]["query"], top_k=max_k, min_score=None)

    results, latencies = [], []
    for sample in dataset:
        started = perf_counter()
        result = retriever.retrieve(sample["query"], top_k=max_k, min_score=None)
        latencies.append((perf_counter() - started) * 1000)
        results.append([candidate.to_legacy_dict() for candidate in result.candidates])

    positives = [(sample, rows) for sample, rows in zip(dataset, results) if sample["answerable"]]
    negatives = [rows for sample, rows in zip(dataset, results) if not sample["answerable"]]
    metrics = {}
    for k in top_ks:
        metrics[str(k)] = aggregate_metrics([
            retrieval_metrics(rows, sample["relevant_items"], k)
            for sample, rows in positives
        ])

    negative_top1 = []
    for rows in negatives:
        if rows:
            score = rows[0].get("raw_score")
            if score is None:
                score = rows[0].get("rrf_score")
            if score is not None:
                negative_top1.append(float(score))

    per_query = []
    for sample, rows, elapsed in zip(dataset, results, latencies):
        per_query.append({
            "id": sample["id"],
            "query": sample["query"],
            "answerable": sample["answerable"],
            "latency_ms": round(elapsed, 4),
            "retrieved": [{"rank": row["rank"], "source": row.get("source"), "section": row.get("section"), "raw_score": row.get("raw_score"), "rrf_score": row.get("rrf_score"), "dense_rank": row.get("dense_rank"), "sparse_rank": row.get("sparse_rank"), "score": row.get("raw_score") if row.get("raw_score") is not None else row.get("rrf_score")} for row in rows],
        })

    return {
        "metrics": metrics,
        "latency": {"count": len(latencies), "mean_ms": statistics.fmean(latencies), "p50_ms": percentile(latencies, 0.5), "p95_ms": percentile(latencies, 0.95), "max_ms": max(latencies),},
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
            comparison[key][metric] = {"dense": dense, "hybrid": hybrid, "absolute_delta": delta, "relative_improvement_percent": delta / abs(dense) * 100 if dense else None}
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
        f"- Top-K: `{report['configuration']['top_k']}`", "",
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
        "- Dense retrieves semantic neighbors; BM25 complements it with exact terms such as class/function names, config keys, error codes and version strings.",
        "- Hybrid runs Dense and Sparse concurrently, retrieves a wider candidate pool in each branch, then fuses ranks with RRF. All modes return the same final Top-K.",
        "- Recall@K measures recovery of labeled relevant sections; MRR measures how early the first relevant result appears; Precision@K uses fixed K as denominator.",
        "- Absolute delta = Hybrid - Dense. Relative change = (Hybrid - Dense) / Dense. Relative change is N/A when Dense is zero.",
        "- Latency includes retrieval calls (embedding, Milvus query and RRF) but not LLM generation. One warm-up call per mode is excluded.",
        "- No shared min_score is applied: dense IP/COSINE, BM25 and RRF scores have different scales. RRF is rank-derived, not a probability.",
        "- This ranking-only experiment does not report FPR: no abstention threshold has been calibrated. Calibrate separate thresholds on a validation set before reporting FPR / Abstention.",
        "- Negative Top-1 scores are diagnostic only and must not be compared across retrieval modes.",
        "- Dataset and corpus fingerprints are recorded. Conclusions apply only to this corpus and labeled query set; add exact-identifier, paraphrase, mixed-language and unanswerable cases before making broad claims.",
        "", "## Configuration", "",
        "```json", json.dumps(report["configuration"], ensure_ascii=False, indent=2), "```",
        "", "## Per-query evidence", "",
    ]
    for mode, result in report["results"].items():
        lines += [f"### {mode}", ""]
        for row in result["per_query"]:
            first = row["retrieved"][0] if row["retrieved"] else None
            hit = f"{first['source']} :: {first.get('section') or ''}" if first else "(no result)"
            lines.append(f"- `{row['id']}` answerable={row['answerable']} latency={row['latency_ms']:.2f}ms top1={hit}")
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Compare Dense, BM25 Sparse and Hybrid RRF retrieval.")
    parser.add_argument("--dataset", type=Path, default=Path("eval/datasets/rag_qa.jsonl"))
    parser.add_argument("--corpus", type=Path, default=Path("data/raw/knowledge"))
    parser.add_argument("--top-k", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--modes", nargs="+", choices=["dense", "sparse", "hybrid"], default=["dense", "sparse", "hybrid"])
    parser.add_argument(
        "--hybrid-candidate-multiplier", type=int, default=None,
        help="Override HYBRID_CANDIDATE_MULTIPLIER for this evaluation (1 is the low-latency setting).",
    )
    parser.add_argument("--output", type=Path, default=Path("eval/reports/hybrid_retrieval_comparison.json"))
    parser.add_argument("--markdown-output", type=Path, default=Path("eval/reports/hybrid_retrieval_comparison.md"))
    args = parser.parse_args()

    if not args.top_k or any(k <= 0 for k in args.top_k):
        raise ValueError("所有 top-k 值都必须是正整数")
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
    files = sorted(p for p in args.corpus.rglob("*") if p.is_file())
    corpus_entries = [{"path": p.as_posix(), "sha256": sha256_file(p)} for p in files]
    corpus_payload = json.dumps(corpus_entries, ensure_ascii=False, sort_keys=True).encode()
    corpus = {
        "root": args.corpus.as_posix(), "file_count": len(files),
        "sha256": hashlib.sha256(corpus_payload).hexdigest(), "files": corpus_entries,
    }

    results = {}
    try:
        for mode in args.modes:
            print(f"Evaluating {mode}...")
            results[mode] = evaluate_mode(mode, dataset, args.top_k)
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
        "experiment": "dense-sparse-hybrid-rrf-v1",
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
            "warmup_per_mode": 1,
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
