"""Compare Flat Hybrid and Hierarchical Hybrid on the exact same labeled dataset."""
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
from app.knowledge.context import format_retrieved_context, limit_context_by_tokens
from app.knowledge.embeddings import count_tokens
from app.rag.factory import (
    close_hierarchical_hybrid_retriever,
    close_hybrid_retriever,
    get_hierarchical_hybrid_retriever,
    get_hybrid_retriever,
)
from eval.retrieval.metrics import (
    aggregate_metrics, parent_context_retrieval_metrics, retrieval_metrics,
)
from scripts.evaluate_hybrid_retrieval import corpus_fingerprint, percentile
from scripts.evaluate_retrieval import load_dataset


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def summarize_latency(values: list[float], repeats: int) -> dict:
    return {
        "sample_count": len(values),
        "repeats": repeats,
        "mean_ms": statistics.fmean(values) if values else None,
        "p50_ms": percentile(values, 0.50),
        "p95_ms": percentile(values, 0.95),
        "max_ms": max(values) if values else None,
    }


def evaluate_retriever(
    name: str,
    retriever,
    dataset: list[dict],
    top_ks: list[int],
    *,
    repeats: int,
    context_budget: int,
    retrieval_pool_multiplier: int = 4,
) -> dict:
    max_k = max(top_ks)
    # Both modes inspect the same pre-final Top-K candidate budget. Flat returns
    # the widened RRF list directly; Hierarchical expands its Leaf pool internally.
    retrieve_k = max_k * retrieval_pool_multiplier if name == "flat_hybrid" else max_k
    # Warm-up is excluded from latency and quality.
    retriever.retrieve(dataset[0]["query"], top_k=retrieve_k, min_score=None)

    latency_rounds: list[list[float]] = []
    final_rows: list[list[dict]] = []
    final_traces: list[dict] = []
    final_context_tokens: list[int] = []

    for _ in range(repeats):
        round_rows: list[list[dict]] = []
        round_traces: list[dict] = []
        round_tokens: list[int] = []
        round_latencies: list[float] = []

        for sample in dataset:
            started = perf_counter()
            result = retriever.retrieve(
                sample["query"], top_k=retrieve_k, min_score=None
            )
            round_latencies.append((perf_counter() - started) * 1000)

            rows = [candidate.to_legacy_dict() for candidate in result.candidates][:max_k]
            bounded = limit_context_by_tokens(rows, max_tokens=context_budget)
            context = format_retrieved_context(bounded)
            round_tokens.append(count_tokens(context))
            round_rows.append(rows)
            round_traces.append({
                "parameters": dict(result.trace.parameters),
                "returned_count": result.trace.returned_count,
                "candidate_count": result.trace.candidate_count,
                "filter_reasons": dict(result.trace.filter_reasons),
            })

        latency_rounds.append(round_latencies)
        final_rows = round_rows
        final_traces = round_traces
        final_context_tokens = round_tokens

    latencies = [value for round_values in latency_rounds for value in round_values]
    positives = [
        (sample, rows)
        for sample, rows in zip(dataset, final_rows)
        if sample["answerable"]
    ]
    negatives = [
        rows for sample, rows in zip(dataset, final_rows)
        if not sample["answerable"]
    ]

    metrics = {
        str(k): aggregate_metrics([
            retrieval_metrics(rows, sample["relevant_items"], k)
            for sample, rows in positives
        ])
        for k in top_ks
    }

    # Keep strict section-level relevance and separately measure whether a
    # returned L1/L2 parent structurally contains the annotated target section.
    parent_context_metrics = {
        str(k): aggregate_metrics([
            parent_context_retrieval_metrics(rows, sample["relevant_items"], k)
            for sample, rows in positives
        ])
        for k in top_ks
    }

    negative_fp = sum(bool(rows) for rows in negatives)
    negative_count = len(negatives)
    merged_parent_counts = [
        int(trace["parameters"].get("merged_parent_count", 0))
        for trace in final_traces
    ]
    merged_leaf_counts = [
        int(
            trace["filter_reasons"].get(
                "auto_merged_l3_chunks",
                trace["filter_reasons"].get("auto_merged_leaf_chunks", 0),
            )
        )
        for trace in final_traces
    ]
    leaf_candidate_counts = [
        int(trace["parameters"].get("leaf_candidate_count", 0))
        for trace in final_traces
    ]
    query_count = len(dataset)
    merged_query_count = sum(count > 0 for count in merged_parent_counts)
    total_merged_leaves = sum(merged_leaf_counts)
    total_leaf_candidates = sum(leaf_candidate_counts)

    per_query = []
    for index, (sample, rows, trace, tokens) in enumerate(
        zip(dataset, final_rows, final_traces, final_context_tokens)
    ):
        query_latencies = [
            round_values[index] for round_values in latency_rounds
        ]
        params = trace["parameters"]
        per_query.append({
            "id": sample["id"],
            "query": sample["query"],
            "answerable": sample["answerable"],
            "latency_ms_median": round(percentile(query_latencies, 0.50), 4),
            "context_tokens": tokens,
            "returned_count": len(rows),
            "top1": (
                f"{rows[0].get('source')} :: "
                f"{rows[0].get('section') or rows[0].get('section_path') or ''}"
                if rows else None
            ),
            "merged_parent_count": int(params.get("merged_parent_count", 0)),
            "auto_merged_leaf_chunks": int(
                trace["filter_reasons"].get(
                    "auto_merged_l3_chunks",
                    trace["filter_reasons"].get("auto_merged_leaf_chunks", 0),
                )
            ),
            "leaf_candidate_count": int(params.get("leaf_candidate_count", 0)),
            "retrieved": [{
                "rank": row["rank"],
                "chunk_id": row.get("chunk_id"),
                "source": row.get("source"),
                "section": row.get("section") or row.get("section_path"),
                "retriever": row.get("retriever"),
                "rrf_score": row.get("rrf_score"),
            } for row in rows],
        })

    return {
        "metrics": metrics,
        "parent_context_metrics": parent_context_metrics,
        "latency": summarize_latency(latencies, repeats),
        "context_tokens": {
            "mean": statistics.fmean(final_context_tokens),
            "median": percentile(final_context_tokens, 0.50),
            "p95": percentile(final_context_tokens, 0.95),
            "max": max(final_context_tokens),
            "budget": context_budget,
        },
        "answerability": {
            "negative_count": negative_count,
            "false_positive_count": negative_fp,
            "false_positive_rate": (
                negative_fp / negative_count if negative_count else None
            ),
            "abstention_rate": (
                (negative_count - negative_fp) / negative_count
                if negative_count else None
            ),
        },
        "auto_merging": {
            "query_count": query_count,
            "queries_with_merge": merged_query_count,
            "query_merge_rate": merged_query_count / query_count,
            "merged_parent_count": sum(merged_parent_counts),
            "mean_merged_parents_per_query": statistics.fmean(
                merged_parent_counts
            ),
            "merged_leaf_count": total_merged_leaves,
            "leaf_candidate_count": total_leaf_candidates,
            "leaf_compression_rate": (
                total_merged_leaves / total_leaf_candidates
                if total_leaf_candidates else 0.0
            ),
        },
        "per_query": per_query,
    }


def markdown_report(report: dict) -> str:
    lines = [
        "# Flat Hybrid vs Hierarchical Hybrid 对照实验",
        "",
        f"- 实验时间（UTC）：{report['generated_at']}",
        f"- Git commit：{report['environment']['git_commit'] or 'unknown'}",
        f"- Dataset：`{report['dataset']['path']}`",
        f"- Dataset SHA256：`{report['dataset']['sha256']}`",
        f"- Query：{report['dataset']['query_count']}（正样本 {report['dataset']['positive_count']} / 负样本 {report['dataset']['negative_count']}）",
        f"- Corpus SHA256：`{report['corpus']['sha256']}`",
        f"- Top-K：{report['configuration']['top_k']}；重复轮数：{report['configuration']['repeats']}",
        "",
        "## 核心指标",
        "",
        "| 检索方案 | K | Precision@K | Precision@Returned | Recall@K | MRR |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for mode, result in report["results"].items():
        for k, values in result["metrics"].items():
            lines.append(
                f"| {mode} | {k} | {values['precision']:.4f} | "
                f"{values['precision_returned']:.4f} | "
                f"{values['recall']:.4f} | {values['mrr']:.4f} |"
            )

    lines += [
        "",
        "## 父节点包含答案的结构覆盖指标",
        "",
        "该指标与章节精确命中分开统计：L3 要求章节精确匹配；L2 章节路径是标注章节的祖先时算覆盖；L1 同源文档根节点视为覆盖该文档中的标注章节。L1/L2 是结构包含代理指标，不代表对答案文本做了语义验证。",
        "",
        "| 检索方案 | K | Precision@K | Precision@Returned | Parent Context Recall@K | MRR |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for mode, result in report["results"].items():
        for k, values in result["parent_context_metrics"].items():
            lines.append(
                f"| {mode} | {k} | {values['precision']:.4f} | "
                f"{values['precision_returned']:.4f} | "
                f"{values['recall']:.4f} | {values['mrr']:.4f} |"
            )

    lines += [
        "",
        "## 延迟与上下文成本",
        "",
        "| 检索方案 | P50 (ms) | P95 (ms) | 平均上下文 Token | P95 Token |",
        "|---|---:|---:|---:|---:|",
    ]
    for mode, result in report["results"].items():
        latency, tokens = result["latency"], result["context_tokens"]
        lines.append(
            f"| {mode} | {latency['p50_ms']:.2f} | {latency['p95_ms']:.2f} | "
            f"{tokens['mean']:.1f} | {tokens['p95']:.1f} |"
        )

    lines += [
        "",
        "## Auto-merging 统计",
        "",
        "| 指标 | Hierarchical Hybrid |",
        "|---|---:|",
    ]
    merging = report["results"]["hierarchical_hybrid"]["auto_merging"]
    for label, key, fmt in (
        ("发生合并的 Query 数", "queries_with_merge", "int"),
        ("Query Merge Rate", "query_merge_rate", "percent"),
        ("合并 Parent 总数", "merged_parent_count", "int"),
        ("平均每 Query 合并 Parent 数", "mean_merged_parents_per_query", "float"),
        ("被 Parent 替代的 Leaf 数", "merged_leaf_count", "int"),
        ("Leaf 压缩率", "leaf_compression_rate", "percent"),
    ):
        value = merging[key]
        shown = f"{value:.2%}" if fmt == "percent" else (
            f"{value:.2f}" if fmt == "float" else str(value)
        )
        lines.append(f"| {label} | {shown} |")

    lines += [
        "",
        "## 负样本拒答表现",
        "",
        "| 检索方案 | False Positive Rate | Abstention Rate |",
        "|---|---:|---:|",
    ]
    for mode, result in report["results"].items():
        item = result["answerability"]
        fpr = "N/A" if item["false_positive_rate"] is None else f"{item['false_positive_rate']:.4f}"
        abstain = "N/A" if item["abstention_rate"] is None else f"{item['abstention_rate']:.4f}"
        lines.append(f"| {mode} | {fpr} | {abstain} |")

    lines += [
        "",
        "## 实验设计与口径",
        "",
        "- 两组读取同一份 JSONL 数据集；报告记录数据集 SHA256，确保 Query 与人工标注一致。",
        "- 两组使用相同的 Milvus Dense / Sparse 后端、Embedding、RRF k、Hybrid candidate multiplier、Top-K 和 min_score=None。",
        "- Flat Hybrid 直接返回 L3 Leaf；Hierarchical Hybrid 在同样的 Dense + BM25 + RRF 之后读取 PostgreSQL ParentStore，并按 leaf_count 覆盖率执行 L3→L2 Auto-merging。",
        "- 质量指标只使用每个方案最后一轮结果；重复轮次用于延迟测量，不把重复 Query 当成额外标注样本。",
        "- 延迟包含检索器调用（Embedding、Dense/Sparse 查询、RRF；分层方案还包含 ParentStore 读取和 Auto-merging），不包含 LLM 生成和上下文 Token 计数。",
        "- 上下文 Token 使用项目现有 count_tokens 与 format_retrieved_context；同一 max_tokens 预算，按检索顺序加入候选。",
        "- Precision / Recall / MRR 沿用 eval.retrieval.metrics，按 source/page/section 评估单元匹配。",
        "- Query Merge Rate = 至少合并一个 Parent 的 Query 数 / 全部 Query 数。",
        "- Leaf Compression Rate = 被 Parent 替代的 Leaf 数 / 分层检索实际召回的 Leaf 候选总数。该指标描述候选压缩，不等价于 Token 节省。",
        "- 负样本 FPR 仅表示检索器是否返回任何候选，不代表 LLM 最终回答错误率。",
        "- 两组共用相同的知识源文件，但使用各自预先构建的 Flat / Hierarchical Collection；实验不会自动重建索引。",
        "",
        "## 配置与环境",
        "",
        "```json",
        json.dumps(report["configuration"], ensure_ascii=False, indent=2),
        "```",
        "",
        "## Per-query 结果",
        "",
    ]
    for mode, result in report["results"].items():
        lines += [f"### {mode}", ""]
        for row in result["per_query"]:
            lines.append(
                f"- `{row['id']}` answerable={row['answerable']} "
                f"latency={row['latency_ms_median']:.2f}ms "
                f"context={row['context_tokens']} tokens "
                f"returned={row['returned_count']} "
                f"merged_parent={row['merged_parent_count']} "
                f"top1={row['top1'] or '(no result)'}"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare Flat Hybrid and Hierarchical Hybrid on one fixed dataset."
    )
    parser.add_argument(
        "--dataset", type=Path,
        default=Path("eval/datasets/rag_qa_expanded.jsonl"),
    )
    parser.add_argument("--corpus", type=Path, default=Path("data/raw/knowledge"))
    parser.add_argument("--top-k", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--context-budget", type=int, default=10000)
    parser.add_argument(
        "--output", type=Path,
        default=Path("eval/reports/flat_hierarchical_comparison.json"),
    )
    parser.add_argument(
        "--markdown-output", type=Path,
        default=Path("eval/reports/flat_hierarchical_comparison.md"),
    )
    args = parser.parse_args()

    if not args.top_k or any(k <= 0 for k in args.top_k):
        raise ValueError("所有 top-k 值都必须是正整数")
    if args.repeats <= 0 or args.context_budget <= 0:
        raise ValueError("--repeats 和 --context-budget 必须是正整数")

    dataset = load_dataset(args.dataset)
    positives = [row for row in dataset if row["answerable"]]
    if not positives:
        raise ValueError("数据集至少需要一个正样本")
    corpus = corpus_fingerprint(args.corpus)

    results = {}
    try:
        flat = get_hybrid_retriever()
        hierarchical = get_hierarchical_hybrid_retriever()
        # Each evaluator performs exactly one warm-up before measuring the same dataset.
        for mode, retriever in (
            ("flat_hybrid", flat),
            ("hierarchical_hybrid", hierarchical),
        ):
            print(f"Evaluating {mode} ({args.repeats} rounds)...")
            results[mode] = evaluate_retriever(
                mode, retriever, dataset, args.top_k,
                repeats=args.repeats, context_budget=args.context_budget,
            )
            print(
                f"  Recall@{max(args.top_k)}="
                f"{results[mode]['metrics'][str(max(args.top_k))]['recall']:.4f}; "
                f"P50={results[mode]['latency']['p50_ms']:.2f}ms; "
                f"P95={results[mode]['latency']['p95_ms']:.2f}ms"
            )
    finally:
        close_hierarchical_hybrid_retriever()
        close_hybrid_retriever()

    def version(name: str) -> str | None:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return None

    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None

    report = {
        "experiment": "flat-vs-hierarchical-hybrid-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "numpy": version("numpy"),
            "sentence_transformers": version("sentence-transformers"),
            "pymilvus": version("pymilvus"),
            "git_commit": commit,
        },
        "dataset": {
            "path": args.dataset.as_posix(),
            "sha256": sha256_file(args.dataset),
            "query_count": len(dataset),
            "positive_count": len(positives),
            "negative_count": len(dataset) - len(positives),
        },
        "corpus": corpus,
        "configuration": {
            "embedding_model": "BAAI/bge-small-zh-v1.5",
            "embedding_dimension": settings.embedding_dimension,
            "dense_backend": settings.vector_store_backend,
            "flat_dense_collection": settings.milvus_collection_name,
            "flat_sparse_collection": settings.milvus_sparse_collection_name,
            "hierarchical_dense_collection": settings.milvus_hierarchical_collection_name,
            "hierarchical_sparse_collection": settings.milvus_hierarchical_sparse_collection_name,
            "parent_store": "PostgreSQL",
            "metric": settings.milvus_metric_type,
            "rrf_k": settings.hybrid_rrf_k,
            "hybrid_candidate_multiplier": settings.hybrid_candidate_multiplier,
            "hierarchical_leaf_candidate_multiplier": 4,
            "flat_rrf_output_pool_multiplier": 4,
            "matched_pre_final_candidate_budget": max(args.top_k) * 4,
            "l3_to_l2_merge_threshold": 0.5,
            "l2_to_l1_merge_threshold": settings.hierarchical_l2_to_l1_merge_threshold,
            "min_children_to_merge": 2,
            "top_k": args.top_k,
            "min_score": None,
            "context_budget": args.context_budget,
            "repeats": args.repeats,
            "warmup_per_retriever": 1,
        },
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    args.markdown_output.write_text(
        markdown_report(report), encoding="utf-8"
    )
    print(f"JSON: {args.output}")
    print(f"Markdown: {args.markdown_output}")


if __name__ == "__main__":
    main()
