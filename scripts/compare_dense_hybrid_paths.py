"""Compare dense-only and hybrid retrieval on flat and hierarchical indexes."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from app.config import settings
from app.rag.factory import (
    close_hierarchical_hybrid_retriever,
    close_hybrid_retriever,
    get_dense_retriever,
    get_hierarchical_hybrid_retriever,
    get_hybrid_retriever,
)
from eval.retrieval.metrics import ndcg_at_k
from scripts.compare_flat_hierarchical_hybrid import evaluate_retriever
from scripts.evaluate_hybrid_retrieval import corpus_fingerprint
from scripts.evaluate_retrieval import load_dataset, sha256_file


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"status": f"unreadable: {exc}"}


def _ndcg_metrics(
    result: dict,
    dataset: list[dict],
    top_ks: list[int],
) -> None:
    sample_by_id = {sample["id"]: sample for sample in dataset}
    positives = [
        (sample_by_id[row["id"]], row["retrieved"])
        for row in result["per_query"]
        if row["answerable"]
    ]
    for k in top_ks:
        result["metrics"][str(k)]["ndcg"] = (
            sum(
                ndcg_at_k(retrieved, sample["relevant_items"], k)
                for sample, retrieved in positives
            )
            / len(positives)
            if positives
            else 0.0
        )


def _delta_contrast(
    results: dict[str, dict],
    left: str,
    right: str,
    top_ks: list[int],
) -> dict:
    return {
        str(k): {
            metric: results[right]["metrics"][str(k)][metric]
            - results[left]["metrics"][str(k)][metric]
            for metric in ("precision", "recall", "mrr", "ndcg")
        }
        for k in top_ks
    }


def _metric_table(
    results: dict[str, dict],
    top_ks: list[int],
) -> list[str]:
    lines = [
        "| 检索方案 | K | Precision@K | Recall@K | MRR | nDCG@K |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for mode, result in results.items():
        for k in top_ks:
            metric = result["metrics"][str(k)]
            lines.append(
                f"| {mode} | {k} | {metric['precision']:.4f} "
                f"| {metric['recall']:.4f} | {metric['mrr']:.4f} "
                f"| {metric['ndcg']:.4f} |"
            )
    return lines


def _delta_table(
    results: dict[str, dict],
    top_ks: list[int],
) -> list[str]:
    contrasts = [
        ("hierarchical_hybrid", "hierarchical_dense"),
        ("flat_hybrid", "flat_dense"),
        ("hierarchical_hybrid", "flat_hybrid"),
    ]
    lines = [
        "| 对比（后者 - 前者） | K | Recall Δ | MRR Δ | nDCG Δ |",
        "|---|---:|---:|---:|---:|",
    ]
    for right, left in contrasts:
        delta = _delta_contrast(results, left, right, top_ks)
        for k in top_ks:
            item = delta[str(k)]
            lines.append(
                f"| {left} → {right} | {k} | {item['recall']:+.4f} "
                f"| {item['mrr']:+.4f} | {item['ndcg']:+.4f} |"
            )
    return lines


def _latency_table(results: dict[str, dict]) -> list[str]:
    lines = [
        "| 检索方案 | P50 ms | P95 ms | 平均 ms | 平均上下文 Tokens |",
        "|---|---:|---:|---:|---:|",
    ]
    for mode, result in results.items():
        latency = result["latency"]
        lines.append(
            f"| {mode} | {latency['p50_ms']:.2f} | {latency['p95_ms']:.2f} "
            f"| {latency['mean_ms']:.2f} "
            f"| {result['context_tokens']['mean']:.1f} |"
        )
    return lines


def markdown_report(report: dict) -> str:
    lines = [
        "# Dense Retrieval 与 Hierarchical Hybrid Retrieval 对照实验",
        "",
        f"- 实验时间（UTC）：{report['generated_at']}",
        f"- Git commit：{report['environment']['git_commit'] or 'unknown'}",
        f"- Dataset：`{report['dataset']['path']}`",
        f"- Dataset SHA256：`{report['dataset']['sha256']}`",
        f"- Query：{report['dataset']['query_count']}（正样本 {report['dataset']['positive_count']} / 负样本 {report['dataset']['negative_count']}）",
        f"- Corpus SHA256：`{report['corpus']['sha256']}`",
        f"- Top-K：{report['configuration']['top_k']}；重复轮数：{report['configuration']['repeats']}",
        f"- 分块：L3 / 扁平 {report['configuration']['hierarchical_leaf_chunk_size']} Tokens，重叠 {report['configuration']['leaf_chunk_overlap']} Tokens",
        "",
        "## 检索配置",
        "",
        f"- Dense Embedding：`{report['configuration']['embedding_model']}`",
        f"- Flat Dense Collection：`{report['configuration']['flat_dense_collection']}`",
        f"- Flat Sparse Collection：`{report['configuration']['flat_sparse_collection']}`",
        f"- Hierarchical Dense Collection：`{report['configuration']['hierarchical_dense_collection']}`",
        f"- Hierarchical Sparse Collection：`{report['configuration']['hierarchical_sparse_collection']}`",
        f"- Flat Chunk 数：{report['configuration']['flat_chunk_count']}；Hierarchical L3 / L2 / L1："
        f"{report['configuration']['hierarchical_l3_count']} / "
        f"{report['configuration']['hierarchical_l2_count']} / "
        f"{report['configuration']['hierarchical_l1_count']}",
        f"- 候选策略：Dense-only 直接取 Top-K；Hybrid 默认 candidate multiplier="
        f"{report['configuration']['hybrid_candidate_multiplier']}，RRF k="
        f"{report['configuration']['rrf_k']}；Hierarchical 内部 Leaf 候选扩大 "
        f"{report['configuration']['hierarchical_leaf_candidate_multiplier']} 倍后再执行 Auto-merging",
        "",
        "## 核心指标",
        "",
        *_metric_table(report["results"], report["configuration"]["top_k"]),
        "",
        "## 关键差分",
        "",
        *_delta_table(report["results"], report["configuration"]["top_k"]),
        "",
        "## 延迟与上下文成本",
        "",
        *_latency_table(report["results"]),
        "",
        "## Auto-merging 统计（Hierarchical Hybrid）",
        "",
        f"- 发生合并的 Query：{report['results']['hierarchical_hybrid']['auto_merging']['queries_with_merge']} / "
        f"{report['results']['hierarchical_hybrid']['auto_merging']['query_count']}",
        f"- Query Merge Rate：{report['results']['hierarchical_hybrid']['auto_merging']['query_merge_rate']:.4f}",
        f"- 合并 Parent 总数：{report['results']['hierarchical_hybrid']['auto_merging']['merged_parent_count']}",
        f"- 被 Parent 替代的 Leaf 总数：{report['results']['hierarchical_hybrid']['auto_merging']['merged_leaf_count']}",
        f"- Leaf 压缩率：{report['results']['hierarchical_hybrid']['auto_merging']['leaf_compression_rate']:.4f}",
        "",
        "## 实验口径",
        "",
        "- 所有模式使用同一份 `rag_qa.jsonl`，质量指标只在 36 条可回答 Query 上宏平均。",
        "- 所有模式 Top-K 均按最终返回的 1 / 3 / 5 条计算；不使用 Reranker，Dense 阈值设置为 `min_score=None`。",
        "- `hierarchical_dense` 与 `hierarchical_hybrid` 共享同一套 L3 叶块；前者只走 Dense，后者先做 Dense+BM25 RRF，再执行 L3→L2→L1 Auto-merging。",
        "- `flat_dense` 与 `flat_hybrid` 共享同一套扁平 Chunk；扁平与分层使用不同的切分结构，因此这两组之间同时包含分块和检索架构差异。",
        "- 延迟只统计 `retriever.retrieve()`，包含 Embedding、Dense/Sparse 查询、RRF；分层路径还包含 ParentStore 读取和 Auto-merging，不包含 LLM 生成和上下文格式化。",
        "- 每个模式先对全部 Query 预热，随后测量 3 轮；平均上下文 Tokens 按 `limit_context_by_tokens(max_tokens=10000)` 后统计。",
        "- 负样本用于统计 False Positive / Abstention；质量指标不包含负样本。",
        "",
        "## 产物",
        "",
        "- 本报告对应的 JSON 含逐 Query 结果、延迟、上下文 Token 和 Auto-merging 明细。",
    ]
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare dense-only and hybrid retrieval on flat and hierarchical indexes."
    )
    parser.add_argument("--dataset", type=Path, default=Path("eval/datasets/rag_qa.jsonl"))
    parser.add_argument("--corpus", type=Path, default=Path("data/raw/knowledge"))
    parser.add_argument("--top-k", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--context-budget", type=int, default=10000)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("eval/reports/dense_vs_hierarchical_hybrid_medical.json"),
    )
    parser.add_argument(
        "--markdown-output",
        type=Path,
        default=Path("eval/reports/dense_vs_hierarchical_hybrid_medical.md"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.top_k or any(k <= 0 for k in args.top_k):
        raise ValueError("所有 top-k 值都必须是正整数")
    if args.repeats <= 0 or args.context_budget <= 0:
        raise ValueError("--repeats 和 --context-budget 必须是正整数")

    dataset = load_dataset(args.dataset)
    corpus = corpus_fingerprint(args.corpus)
    flat_manifest = _read_json(
        Path("data/index") / f"milvus_{settings.milvus_collection_name}_manifest.json"
    )
    hierarchical_manifest = _read_json(
        Path("eval/reports/hierarchical_rerank_medical_manifest.json")
    )

    results: dict[str, dict] = {}
    try:
        flat_dense = get_dense_retriever()
        flat_hybrid = get_hybrid_retriever()
        hierarchical = get_hierarchical_hybrid_retriever()
        hierarchical_dense = hierarchical.hybrid.dense_retriever
        hierarchical_leaf_multiplier = hierarchical.leaf_candidate_multiplier
        retrievers = [
            ("flat_dense", flat_dense),
            ("flat_hybrid", flat_hybrid),
            ("hierarchical_dense", hierarchical_dense),
            ("hierarchical_hybrid", hierarchical),
        ]
        for name, retriever in retrievers:
            print(f"Evaluating {name} ({args.repeats} rounds)...")
            for sample in dataset:
                retriever.retrieve(
                    sample["query"], top_k=max(args.top_k), min_score=None
                )
            result = evaluate_retriever(
                name,
                retriever,
                dataset,
                args.top_k,
                repeats=args.repeats,
                context_budget=args.context_budget,
                retrieval_pool_multiplier=1,
            )
            _ndcg_metrics(result, dataset, args.top_k)
            results[name] = result
            print(
                f"  Recall@{max(args.top_k)}="
                f"{result['metrics'][str(max(args.top_k))]['recall']:.4f}; "
                f"P50={result['latency']['p50_ms']:.2f}ms"
            )
    finally:
        close_hierarchical_hybrid_retriever()
        close_hybrid_retriever()

    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None

    report = {
        "experiment": "dense-vs-hybrid-retrieval",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "git_commit": commit,
        },
        "dataset": {
            "path": args.dataset.as_posix(),
            "sha256": sha256_file(args.dataset),
            "query_count": len(dataset),
            "positive_count": sum(bool(sample["answerable"]) for sample in dataset),
            "negative_count": sum(not sample["answerable"] for sample in dataset),
        },
        "corpus": corpus,
        "configuration": {
            "top_k": args.top_k,
            "repeats": args.repeats,
            "min_score": None,
            "reranker_enabled": False,
            "embedding_model": flat_manifest.get("embedding_model"),
            "embedding_dimension": settings.embedding_dimension,
            "hybrid_candidate_multiplier": settings.hybrid_candidate_multiplier,
            "rrf_k": settings.hybrid_rrf_k,
            "hierarchical_leaf_candidate_multiplier": hierarchical_leaf_multiplier,
            "hierarchical_parent_chunk_size": hierarchical_manifest.get("parent_chunk_size"),
            "hierarchical_leaf_chunk_size": hierarchical_manifest.get("leaf_chunk_size"),
            "leaf_chunk_overlap": hierarchical_manifest.get("leaf_chunk_overlap"),
            "flat_dense_collection": settings.milvus_collection_name,
            "flat_sparse_collection": settings.milvus_sparse_collection_name,
            "hierarchical_dense_collection": settings.milvus_hierarchical_collection_name,
            "hierarchical_sparse_collection": settings.milvus_hierarchical_sparse_collection_name,
            "flat_chunk_count": flat_manifest.get("chunk_count"),
            "hierarchical_l3_count": hierarchical_manifest.get("l3_count"),
            "hierarchical_l2_count": hierarchical_manifest.get("l2_count"),
            "hierarchical_l1_count": hierarchical_manifest.get("l1_count"),
        },
        "results": results,
        "contrasts": {
            "hierarchical_hybrid_minus_hierarchical_dense": _delta_contrast(
                results, "hierarchical_dense", "hierarchical_hybrid", args.top_k
            ),
            "flat_hybrid_minus_flat_dense": _delta_contrast(
                results, "flat_dense", "flat_hybrid", args.top_k
            ),
            "hierarchical_hybrid_minus_flat_hybrid": _delta_contrast(
                results, "flat_hybrid", "hierarchical_hybrid", args.top_k
            ),
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    args.markdown_output.write_text(markdown_report(report), encoding="utf-8")
    print(f"JSON 报告：{args.output}")
    print(f"Markdown 报告：{args.markdown_output}")


if __name__ == "__main__":
    main()
