"""评估 Agent 实际使用的 LangChain FAISS Retriever，并执行阈值扫描。"""
import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from app.rag.service import RAGService
from eval.retrieval.error_analysis import analyze_dataset
from eval.retrieval.metrics import aggregate_metrics, retrieval_metrics


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def section_exists(content: str, section_path: str) -> bool:
    """检查形如 '一级标题 > 二级标题' 的 Markdown 标题路径是否存在。"""
    expected = [part.strip() for part in section_path.split(">")]
    if not expected or any(not part for part in expected):
        return False

    heading_stack: list[tuple[int, str]] = []
    for line in content.splitlines():
        match = re.match(r"^(#{1,6})\\s+(.+?)\\s*#*\\s*$", line)
        if not match:
            continue
        level = len(match.group(1))
        title = match.group(2).strip()
        while heading_stack and heading_stack[-1][0] >= level:
            heading_stack.pop()
        heading_stack.append((level, title))
        if [name for _, name in heading_stack] == expected:
            return True
    return False


def load_dataset(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"评估数据集不存在：{path}")
    rows, seen_ids = [], set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number} JSON 格式错误：{exc}") from exc
        if not isinstance(item, dict) or not isinstance(item.get("query"), str) or not item["query"].strip():
            raise ValueError(f"{path}:{line_number} query 必须是非空字符串")
        sample_id = item.get("id")
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError(f"{path}:{line_number} 缺少有效 id")
        if sample_id in seen_ids:
            raise ValueError(f"{path}:{line_number} id 重复：{sample_id}")
        seen_ids.add(sample_id)
        relevant = item.get("relevant_items")
        if not isinstance(relevant, list) or not relevant:
            raise ValueError(f"{path}:{line_number} relevant_items 必须是非空数组")
        for label in relevant:
            if not isinstance(label, dict) or not isinstance(label.get("source"), str):
                raise ValueError(f"{path}:{line_number} relevant_item 必须包含 source")
            if not isinstance(label.get("section"), str) or not label["section"].strip():
                raise ValueError(f"{path}:{line_number} 每条标注必须指定 section")
            source_path = Path(label["source"])
            if not source_path.is_file():
                raise FileNotFoundError(f"{path}:{line_number} 标注来源不存在：{source_path}")
            content = source_path.read_text(encoding="utf-8")
            if not section_exists(content, label["section"]):
                raise ValueError(
                    f"{path}:{line_number} 标注章节路径不在来源文件的 Markdown 标题层级中："
                    f"{label['section']}"
                )
        rows.append(item)
    if not rows:
        raise ValueError(f"评估数据集为空：{path}")
    return rows


def git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def markdown_report(report: dict) -> str:
    lines = [
        "# Dense Retrieval Baseline",
        "",
        f"- 生成时间（UTC）：{report['generated_at']}",
        f"- Git commit：{report['environment']['git_commit'] or 'unknown'}",
        f"- 数据集：`{report['dataset']['path']}`",
        f"- Dataset SHA256：`{report['dataset']['sha256']}`",
        f"- Query 数量：{report['dataset']['query_count']}",
        f"- Embedding：`{report['configuration']['embedding_model']}`",
        f"- FAISS：`{report['configuration']['index_type']}`",
        "",
        "## 阈值实验",
        "",
    ]
    for experiment in report["experiments"]:
        lines.extend([
            f"### min_score = {experiment['min_score']:.3f}",
            "",
            "| K | Precision@K* | Recall@K | MRR |",
            "|---:|---:|---:|---:|",
        ])
        for k, metrics in experiment["metrics"].items():
            lines.append(
                f"| {k} | {metrics['precision']:.4f} | "
                f"{metrics['recall']:.4f} | {metrics['mrr']:.4f} |"
            )
        lines.extend([
            "",
            f"- Empty Rate：{experiment['empty_rate']:.4f}",
            f"- Top-1 hit / Top-K only / Missed："
            f"{experiment['error_analysis']['top1_hit']} / "
            f"{experiment['error_analysis']['topk_only']} / "
            f"{experiment['error_analysis']['missed']}",
            "",
        ])
    lines.extend([
        "## 指标定义与实验边界",
        "",
        "- 指标对 Query 做宏平均。",
        "- *Precision@K 按 source/page/section 去重后的检索单元计算，不是逐 chunk precision。",
        "- Recall@K 的分母是人工标注 relevant_items 数量。",
        "- MRR 使用首次命中的排名。",
        "- Empty Rate 是过滤阈值后无结果的 Query 比例。",
        "- IndexFlatIP 返回原始内积分数；Query 与文档向量均 L2 归一化时，内积等于 cosine similarity。",
        "- 本报告记录实验配置和数据指纹；指标必须来自实际运行，不预填虚构数值。",
        "",
    ])
    return "\n".join(lines)


def parse_args():
    parser = argparse.ArgumentParser(description="Dense Retrieval 基线评估和 min_score 阈值扫描")
    parser.add_argument("--dataset", type=Path, default=Path("eval/datasets/rag_qa.jsonl"))
    parser.add_argument("--top-k", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--min-score", type=float, default=None, help="单阈值兼容参数")
    parser.add_argument("--min-scores", type=float, nargs="+", default=[0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    parser.add_argument("--output", type=Path, default=Path("eval/reports/dense_baseline.json"))
    parser.add_argument("--markdown-output", type=Path, default=Path("eval/reports/dense_baseline.md"))
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.top_k or any(isinstance(k, bool) or k <= 0 for k in args.top_k):
        raise ValueError("所有 top-k 值都必须是正整数")
    thresholds = [args.min_score] if args.min_score is not None else args.min_scores
    if not thresholds or any(not math.isfinite(float(x)) for x in thresholds):
        raise ValueError("min_score 阈值必须是非空的有限数值列表")

    dataset = load_dataset(args.dataset)
    max_k = max(args.top_k)
    print(f"评估样本数：{len(dataset)}；Top-K：{args.top_k}；阈值：{thresholds}")
    service = RAGService()

    # BGE 向量 L2 归一化后，余弦相似度理论范围为 [-1, 1]。
    # 先以低于该范围的阈值取回完整 Top-K，再在同一批结果上做阈值扫描。
    raw_results = [
        service.retrieve(sample["query"], top_k=max_k, min_score=-2.0)
        for sample in dataset
    ]

    experiments = []
    for threshold in thresholds:
        filtered = [
            [row for row in results if row["score"] >= threshold]
            for results in raw_results
        ]
        metrics_by_k = {}
        for k in args.top_k:
            per_query = [
                retrieval_metrics(results, sample["relevant_items"], k)
                for sample, results in zip(dataset, filtered)
            ]
            metrics_by_k[str(k)] = aggregate_metrics(per_query)
        analysis = analyze_dataset(dataset, filtered, args.top_k)
        categories = {
            key: sum(row["category"] == key for row in analysis)
            for key in ("top1_hit", "topk_only", "missed")
        }
        experiments.append({
            "min_score": float(threshold),
            "metrics": metrics_by_k,
            "empty_rate": sum(not rows for rows in filtered) / len(dataset),
            "error_analysis": categories,
            "per_query": analysis,
        })

    source_files = sorted({
        label["source"] for sample in dataset for label in sample["relevant_items"]
    })
    corpus = [
        {"path": source, "sha256": sha256_file(Path(source))}
        for source in source_files
    ]
    report = {
        "experiment": "dense-baseline-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "numpy": package_version("numpy"),
            "faiss_cpu": package_version("faiss-cpu"),
            "sentence_transformers": package_version("sentence-transformers"),
            "git_commit": git_commit(),
        },
        "dataset": {
            "path": str(args.dataset),
            "sha256": sha256_file(args.dataset),
            "query_count": len(dataset),
        },
        "corpus": corpus,
        "configuration": {
            "embedding_model": "BAAI/bge-small-zh-v1.5",
            "dimension": 512,
            "normalization": "L2",
            "query_instruction": "为这个句子生成表示以用于检索相关文章：",
            "index_type": "FAISS IndexFlatIP",
            "distance_strategy": "MAX_INNER_PRODUCT",
            "score_definition": "raw inner product; cosine similarity for L2-normalized vectors",
            "chunk_size": 500,
            "chunk_overlap": 80,
            "top_k": args.top_k,
            "thresholds": [float(x) for x in thresholds],
        },
        "experiments": experiments,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    args.markdown_output.write_text(markdown_report(report), encoding="utf-8")
    print(f"JSON 报告：{args.output}")
    print(f"Markdown 报告：{args.markdown_output}")
    for experiment in experiments:
        print(f"\nmin_score={experiment['min_score']:.3f}")
        for k, values in experiment["metrics"].items():
            print(
                f"  K={k}: P={values['precision']:.4f}, "
                f"R={values['recall']:.4f}, MRR={values['mrr']:.4f}"
            )
        print(f"  Empty Rate={experiment['empty_rate']:.4f}")


if __name__ == "__main__":
    main()
