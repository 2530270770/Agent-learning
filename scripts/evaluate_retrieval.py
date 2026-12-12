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
        match = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line)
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
            raise ValueError(f"{path}:{line_number} 不是合法 JSON：{exc}") from exc

        if not isinstance(item, dict):
            raise ValueError(f"{path}:{line_number} 每条标注必须是 JSON 对象")

        # 先检查 TODO 占位来源，确保数据集错误能给出直接、可操作的提示。
        relevant = item.get("relevant_items")
        if isinstance(relevant, list):
            for label in relevant:
                if isinstance(label, dict):
                    source = label.get("source")
                    if isinstance(source, str) and "TODO" in source.upper():
                        raise ValueError(f"{path}:{line_number} 标注来源不能使用 TODO 占位值")

        if not isinstance(item.get("query"), str) or not item["query"].strip():
            raise ValueError(f"{path}:{line_number} query 必须是非空字符串")

        sample_id = item.get("id")
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError(f"{path}:{line_number} 缺少有效 id")
        if sample_id in seen_ids:
            raise ValueError(f"{path}:{line_number} id 重复：{sample_id}")
        seen_ids.add(sample_id)

        answerable = item.get("answerable", True)
        if not isinstance(answerable, bool):
            raise ValueError(f"{path}:{line_number} answerable 必须是布尔值")

        if not isinstance(relevant, list):
            raise ValueError(f"{path}:{line_number} relevant_items 必须是数组")
        if answerable and not relevant:
            raise ValueError(f"{path}:{line_number} 正样本必须标注 relevant_items")
        if not answerable and relevant:
            raise ValueError(f"{path}:{line_number} 负样本 relevant_items 必须为空数组")

        if not answerable:
            if not isinstance(item.get("negative_type"), str) or not item["negative_type"].strip():
                raise ValueError(f"{path}:{line_number} 负样本必须指定 negative_type")
            if not isinstance(item.get("negative_reason"), str) or not item["negative_reason"].strip():
                raise ValueError(f"{path}:{line_number} 负样本必须指定 negative_reason")

        for label in relevant:
            if not isinstance(label, dict) or not isinstance(label.get("source"), str):
                raise ValueError(f"{path}:{line_number} relevant_item 必须包含 source")

            has_section = isinstance(label.get("section"), str) and bool(label["section"].strip())
            page = label.get("page")
            has_page = isinstance(page, int) and not isinstance(page, bool) and page > 0
            if not has_section and not has_page:
                raise ValueError(
                    f"{path}:{line_number} 每条标注必须指定 section 或正整数 page"
                )

            source_path = Path(label["source"])
            if not source_path.is_file():
                raise FileNotFoundError(f"{path}:{line_number} 标注来源不存在：{source_path}")

            # 只有 Markdown 章节标注才需要解析正文标题；页码标注只校验来源文件存在。
            if has_section:
                content = source_path.read_text(encoding="utf-8")
                if not section_exists(content, label["section"]):
                    raise ValueError(
                        f"{path}:{line_number} 标注章节路径不在来源文件的 Markdown 标题层级中："
                        f"{label['section']}"
                    )

        item["answerable"] = answerable
        rows.append(item)

    if not rows:
        raise ValueError(f"评估数据集为空：{path}")
    return rows

def summarize_results(results: list[dict], limit: int = 5) -> list[dict]:
    """保留可读的 Top-K 证据，便于人工复核失败案例。"""
    return [
        {
            "rank": rank,
            "source": item.get("source"),
            "section": item.get("section"),
            "page": item.get("page"),
            "score": float(item["score"]),
            "content_preview": str(item.get("content", "")).replace("\r\n", " ").replace("\n", " ")[:180],
        }
        for rank, item in enumerate(results[:limit], start=1)
    ]


def analyze_negative_dataset(
    dataset: list[dict],
    raw_results: list[list[dict]],
    filtered_results: list[list[dict]],
    top_k_values: list[int],
) -> dict:
    """负样本不计算 Recall；统计阈值后仍被检索器接受的比例。"""
    if not (len(dataset) == len(raw_results) == len(filtered_results)):
        raise ValueError("negative dataset 与检索结果数量不一致")
    per_query = []
    for sample, raw, filtered in zip(dataset, raw_results, filtered_results):
        per_query.append({
            "id": sample["id"],
            "query": sample["query"],
            "negative_type": sample["negative_type"],
            "negative_reason": sample["negative_reason"],
            "max_raw_score": float(raw[0]["score"]) if raw else None,
            "category": "false_positive" if filtered else "abstained",
            "top_results": summarize_results(raw, max(top_k_values)),
            "thresholded_results": summarize_results(filtered, max(top_k_values)),
        })

    false_positives = sum(bool(results) for results in filtered_results)
    count = len(dataset)
    metrics = {
        "false_positive_rate": false_positives / count if count else 0.0,
        "abstention_rate": (count - false_positives) / count if count else 0.0,
        "false_positive_count": false_positives,
        "negative_count": count,
    }
    by_type = {}
    for negative_type in sorted({sample["negative_type"] for sample in dataset}):
        indices = [
            index for index, sample in enumerate(dataset)
            if sample["negative_type"] == negative_type
        ]
        type_fp = sum(bool(filtered_results[index]) for index in indices)
        type_count = len(indices)
        by_type[negative_type] = {
            "false_positive_rate": type_fp / type_count if type_count else 0.0,
            "abstention_rate": (type_count - type_fp) / type_count if type_count else 0.0,
            "false_positive_count": type_fp,
            "negative_count": type_count,
        }
    return {"metrics": metrics, "by_negative_type": by_type, "per_query": per_query}


def score_summary(values: list[float]) -> dict:
    """Summarize raw top-1 scores without treating similarity as probability."""
    if not values:
        return {"count": 0, "min": None, "p25": None, "median": None, "p75": None, "max": None}
    ordered = sorted(float(value) for value in values)

    def percentile(fraction: float) -> float:
        position = (len(ordered) - 1) * fraction
        lower = math.floor(position)
        upper = math.ceil(position)
        if lower == upper:
            return ordered[lower]
        return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)

    return {
        "count": len(ordered),
        "min": ordered[0],
        "p25": percentile(0.25),
        "median": percentile(0.5),
        "p75": percentile(0.75),
        "max": ordered[-1],
    }


def answerability_metrics(positive_results: list[list[dict]], negative_results: list[list[dict]]) -> dict:
    """Query-level answerability classification induced by whether retrieval returned anything."""
    tp = sum(bool(rows) for rows in positive_results)
    fn = len(positive_results) - tp
    fp = sum(bool(rows) for rows in negative_results)
    tn = len(negative_results) - fp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    total = tp + tn + fp + fn
    return {
        "true_positive": tp, "false_negative": fn,
        "false_positive": fp, "true_negative": tn,
        "precision": precision, "recall": recall,
        "specificity": specificity, "f1": f1,
        "accuracy": (tp + tn) / total if total else 0.0,
        "positive_count": tp + fn, "negative_count": tn + fp,
    }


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
        f"- Query 数量：{report['dataset']['query_count']} "
        f"（正样本 {report['dataset']['positive_count']} / 负样本 {report['dataset']['negative_count']}）",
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
            "| K | Precision@K | Precision@Returned* | Recall@K | MRR |",
            "|---:|---:|---:|---:|---:|",
        ])
        for k, metrics in experiment["metrics"].items():
            lines.append(
                f"| {k} | {metrics['precision']:.4f} | "
                f"{metrics['precision_returned']:.4f} | "
                f"{metrics['recall']:.4f} | {metrics['mrr']:.4f} |"
            )
        lines.extend([
            "",
            f"- Empty Rate：{experiment['empty_rate']:.4f}",
            f"- 正样本 Top-1 hit / Top-K only / Missed："
            f"{experiment['error_analysis']['top1_hit']} / "
            f"{experiment['error_analysis']['topk_only']} / "
            f"{experiment['error_analysis']['missed']}",
            "",
            "#### 负样本拒答表现",
            "",
            "| False Positive Rate | Abstention Rate | FP 数量 |",
            "|---:|---:|---:|",
        ])
        negative_metrics = experiment["negative_analysis"]["metrics"]
        lines.append(
            f"| {negative_metrics['false_positive_rate']:.4f} | "
            f"{negative_metrics['abstention_rate']:.4f} | "
            f"{negative_metrics['false_positive_count']} |"
        )
        for negative_type, type_metrics in experiment["negative_analysis"].get("by_negative_type", {}).items():
            lines.append(
                f"- {negative_type}: FPR={type_metrics['false_positive_rate']:.4f}, "
                f"Abstention={type_metrics['abstention_rate']:.4f} "
                f"({type_metrics['false_positive_count']}/{type_metrics['negative_count']} false positives)"
            )
        lines.extend(["", ""])

    diagnostics = report.get("score_diagnostics", {})
    lines.extend([
        "## 原始相似度分数分布（阈值过滤前）",
        "",
        "| 样本组 | 数量 | Min | P25 | Median | P75 | Max |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for key, label in (
        ("positive_raw_top1", "正样本 Top-1"),
        ("positive_relevant_best", "正样本相关章节候选"),
        ("negative_raw_top1", "负样本 Top-1"),
    ):
        item = diagnostics.get(key, {})
        values = [item.get(name) for name in ("min", "p25", "median", "p75", "max")]
        rendered = [f"{value:.4f}" if value is not None else "N/A" for value in values]
        lines.append(f"| {label} | {item.get('count', 0)} | " + " | ".join(rendered) + " |")
    lines.extend(["", "## Query 可回答性分类表现", ""])
    lines.append("| 阈值 | Precision | Recall | Specificity | F1 | Accuracy |")
    lines.append("|---:|---:|---:|---:|---:|---:|")
    for experiment in report["experiments"]:
        item = experiment["answerability_metrics"]
        lines.append(
            f"| {experiment['min_score']:.3f} | {item['precision']:.4f} | "
            f"{item['recall']:.4f} | {item['specificity']:.4f} | "
            f"{item['f1']:.4f} | {item['accuracy']:.4f} |"
        )
    lines.extend(["",])
    lines.extend([
        "## 指标定义与实验边界",
        "",
        "- 指标对 Query 做宏平均。",
        "- Precision@K = Top-K 中命中的去重 source/page/section 单元数 / 固定 K；未返回满 K 条时仍以 K 为分母。",
        "- Precision@Returned* = 命中的去重评估单元 / 实际返回的去重评估单元；用于观察返回结果纯度，不能替代固定 K 的 Precision@K。",
        "- Recall@K 的分母是人工标注 relevant_items 数量；允许一条 Query 标注多个相关章节。",
        "- MRR 使用首次命中的排名。",
        "- Empty Rate 是正样本过滤阈值后无结果的比例。",
        "- 负样本 FPR / Abstention 是 Query-level 指标，与 K 无关；检索器只要返回至少一个候选就记为 false positive。",
        "- Query-level answerability precision/recall/specificity/F1/accuracy 将“是否返回候选”作为可回答预测，不等于最终 LLM 答案正确率。",
        "- Raw Top-1 score 分布用于观察正负样本分数重叠；相似度分数不是概率或置信度。",
        "- IndexFlatIP 返回原始内积分数；Query 与文档向量均 L2 归一化时，内积等于 cosine similarity。",
        "- 本报告记录实验配置和数据指纹；指标必须来自实际运行，不预填虚构数值。",
        "",
    ])
    return "\n".join(lines)


def read_index_manifest() -> dict:
    manifest_path = Path("data/index/langchain_faiss/index_manifest.json")
    if not manifest_path.is_file():
        return {"status": "missing; rebuild index with the current builder to record chunk settings"}
    try:
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"status": f"unreadable: {exc}"}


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
    positive_dataset = [sample for sample in dataset if sample["answerable"]]
    negative_dataset = [sample for sample in dataset if not sample["answerable"]]
    max_k = max(args.top_k)
    print(
        f"评估样本数：{len(dataset)}（正样本 {len(positive_dataset)}，"
        f"负样本 {len(negative_dataset)}）；Top-K：{args.top_k}；阈值：{thresholds}"
    )
    service = RAGService()

    # BGE 向量 L2 归一化后，余弦相似度理论范围为 [-1, 1]。
    # 先以低于该范围的阈值取回完整 Top-K，再在同一批候选上做阈值扫描。
    raw_results = [
        [candidate.to_legacy_dict() for candidate in service.retrieve(sample["query"], top_k=max_k, min_score=-2.0).candidates]
        for sample in dataset
    ]
    positive_raw = [results for sample, results in zip(dataset, raw_results) if sample["answerable"]]
    negative_raw = [results for sample, results in zip(dataset, raw_results) if not sample["answerable"]]

    experiments = []
    for threshold in thresholds:
        filtered_all = [
            [row for row in results if row["score"] >= threshold]
            for results in raw_results
        ]
        positive_filtered = [
            results for sample, results in zip(dataset, filtered_all) if sample["answerable"]
        ]
        negative_filtered = [
            results for sample, results in zip(dataset, filtered_all) if not sample["answerable"]
        ]
        metrics_by_k = {}
        for k in args.top_k:
            per_query = [
                retrieval_metrics(results, sample["relevant_items"], k)
                for sample, results in zip(positive_dataset, positive_filtered)
            ]
            metrics_by_k[str(k)] = aggregate_metrics(per_query)
        analysis = analyze_dataset(positive_dataset, positive_filtered, args.top_k)
        for row, raw, thresholded in zip(analysis, positive_raw, positive_filtered):
            row["raw_top_results"] = summarize_results(raw, max_k)
            row["thresholded_results"] = summarize_results(thresholded, max_k)
        categories = {
            key: sum(row["category"] == key for row in analysis)
            for key in ("top1_hit", "topk_only", "missed")
        }
        negative_analysis = analyze_negative_dataset(
            negative_dataset, negative_raw, negative_filtered, args.top_k
        ) if negative_dataset else {"metrics": {
            "false_positive_rate": 0.0, "abstention_rate": 0.0,
            "false_positive_count": 0, "negative_count": 0,
        }, "by_negative_type": {}, "per_query": []}
        experiments.append({
            "min_score": float(threshold),
            "metrics": metrics_by_k,
            "empty_rate": (
                sum(not rows for rows in positive_filtered) / len(positive_filtered)
                if positive_filtered else 0.0
            ),
            "error_analysis": categories,
            "per_query": analysis,
            "negative_analysis": negative_analysis,
            "answerability_metrics": answerability_metrics(positive_filtered, negative_filtered),
        })

    source_files = sorted({
        label["source"] for sample in positive_dataset for label in sample["relevant_items"]
    })
    corpus = [
        {"path": source, "sha256": sha256_file(Path(source))}
        for source in source_files
    ]
    report = {
        "experiment": "dense-baseline-v2",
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
            "positive_count": len(positive_dataset),
            "negative_count": len(negative_dataset),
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
            "chunking": read_index_manifest(),
            "top_k": args.top_k,
            "thresholds": [float(x) for x in thresholds],
        },
        "score_diagnostics": {
            "positive_raw_top1": score_summary([rows[0]["score"] for rows in positive_raw if rows]),
            "negative_raw_top1": score_summary([rows[0]["score"] for rows in negative_raw if rows]),
            "positive_relevant_best": score_summary([
                result["score"]
                for sample, rows in zip(positive_dataset, positive_raw)
                for result in rows
                if any(
                    str(result.get("source", "")).replace("\\", "/").endswith(
                        label["source"].replace("\\", "/")
                    )
                    and result.get("section") == label.get("section")
                    and ("page" not in label or result.get("page") == label["page"])
                    for label in sample["relevant_items"]
                )
            ]),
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
        print(f"  Positive Empty Rate={experiment['empty_rate']:.4f}")
        values = experiment["negative_analysis"]["metrics"]
        print(
            f"  Negative query-level: FPR={values['false_positive_rate']:.4f}, "
            f"Abstention={values['abstention_rate']:.4f}"
        )
        print(f"  Answerability F1={experiment['answerability_metrics']['f1']:.4f}")


if __name__ == "__main__":
    main()
