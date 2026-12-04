"""运行离线 RAG 检索评估。

示例：
uv run python -m scripts.evaluate_retrieval --top-k 1 3 5
uv run python -m scripts.evaluate_retrieval --dataset eval/datasets/rag_qa.jsonl --top-k 3 --min-score 0.2
"""

import argparse
import json
from pathlib import Path
from eval.retrieval.error_analysis import analyze_dataset
from app.knowledge.retriever import Retriever
from eval.retrieval.metrics import aggregate_metrics, retrieval_metrics


def load_dataset(path: Path) -> list[dict]:
    """加载 JSONL，并检查每条样本的必要字段。"""
    if not path.exists():
        raise FileNotFoundError(f"评估数据集不存在：{path}")

    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number} 不是合法 JSON：{exc}") from exc

        if not item.get("query", "").strip():
            raise ValueError(f"{path}:{line_number} 缺少 query")
        if not isinstance(item.get("relevant_items"), list) or not item["relevant_items"]:
            raise ValueError(f"{path}:{line_number} 的 relevant_items 必须是非空数组")
        for relevant in item["relevant_items"]:
            if not relevant.get("source") or str(relevant["source"]).startswith("TODO:"):
                raise ValueError(
                    f"{path}:{line_number} 仍包含 TODO source，请先标注真实知识库文件路径"
                )
        rows.append(item)

    if not rows:
        raise ValueError(f"评估数据集为空：{path}")
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="离线评估 FAISS RAG 检索质量")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("eval/datasets/rag_qa.jsonl"),
        help="JSONL 格式的人工标注数据集",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        nargs="+",
        default=[1, 3, 5],
        help="需要评估的 K 值，例如 --top-k 1 3 5",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=0.0,
        help="传给 Retriever 的最低相似度阈值",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if any(k <= 0 for k in args.top_k):
        raise ValueError("所有 top-k 值都必须大于 0")

    dataset = load_dataset(args.dataset)
    max_k = max(args.top_k)

    print(f"评估样本数：{len(dataset)}")
    print(f"加载 Retriever，top_k={max_k}, min_score={args.min_score} ...")
    retriever = Retriever()

    all_rows = {k: [] for k in args.top_k}
    all_retrieval_results = []
    for index, sample in enumerate(dataset, start=1):
        results = retriever.retrieve(
            query=sample["query"],
            top_k=max_k,
            min_score=args.min_score,
        )
        all_retrieval_results.append(results)
        print(f"\n[{index}/{len(dataset)}] {sample.get('id', '未命名')}：{sample['query']}")
        for rank, result in enumerate(results, start=1):
            print(
                f"  {rank}. score={result.get('score', 0.0):.4f} "
                f"source={result.get('source', '未知来源')} "
                f"page={result.get('page', '-')} "
                f"section={result.get('section', '-')}"
            )

        for k in args.top_k:
            all_rows[k].append(
                retrieval_metrics(results, sample["relevant_items"], k)
            )

    print("\n========== RAG Retrieval Evaluation ==========")
    print(f"{'K':<8}{'Precision@K':>16}{'Recall@K':>14}{'MRR':>12}")
    for k in args.top_k:
        metrics = aggregate_metrics(all_rows[k])
        print(
            f"{k:<8}{metrics['precision']:>16.4f}"
            f"{metrics['recall']:>14.4f}{metrics['mrr']:>12.4f}"
        )
    # 错误分析
    analyses = analyze_dataset(
        dataset,
        all_retrieval_results,
        args.top_k,
    )

    print("\n========== Retrieval Error Analysis ==========")

    for item in analyses:
        if item["category"] == "top1_hit":
            continue

        print(f"\nID: {item['id']}")
        print(f"Query: {item['query']}")
        print(f"Category: {item['category']}")
        print(f"First hit rank: {item['first_hit_rank']}")

        for name, hit in item["hits"].items():
            print(f"{name}: {hit}")


if __name__ == "__main__":
    main()
