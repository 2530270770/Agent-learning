"""Evaluate the exact LangChain Retriever used by the Agent.

Examples:
  uv run python -m scripts.evaluate_retrieval --top-k 1 3 5
  uv run python -m scripts.evaluate_retrieval --dataset eval/datasets/rag_qa.jsonl --top-k 3 --min-score 0.40
"""
import argparse
import json
from pathlib import Path

from app.rag.service import RAGService
from eval.retrieval.error_analysis import analyze_dataset
from eval.retrieval.metrics import aggregate_metrics, retrieval_metrics


def load_dataset(path: Path) -> list[dict]:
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
                raise ValueError(f"{path}:{line_number} 仍包含 TODO source，请先标注真实知识库文件路径")
        rows.append(item)
    if not rows:
        raise ValueError(f"评估数据集为空：{path}")
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="离线评估 Agent 使用的 LangChain FAISS Retriever")
    parser.add_argument("--dataset", type=Path, default=Path("eval/datasets/rag_qa.jsonl"))
    parser.add_argument("--top-k", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--min-score", type=float, default=0.40)
    parser.add_argument(
        "--min-scores",
        type=float,
        nargs="+",
        default=[0.40],
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if any(k <= 0 for k in args.top_k):
        raise ValueError("所有 top-k 值都必须大于 0")
    dataset = load_dataset(args.dataset)
    max_k = max(args.top_k)
    print(f"评估样本数：{len(dataset)}")
    print(f"加载 Agent Retriever，top_k={max_k}, min_score={args.min_score} ...")
    rag_service = RAGService()
    all_rows = {k: [] for k in args.top_k}
    all_results = []
    for index, sample in enumerate(dataset, start=1):
        results = rag_service.retrieve(sample["query"], top_k=max_k, min_score=args.min_score)
        all_results.append(results)
        print(f"\n[{index}/{len(dataset)}] {sample.get('id', '未命名')}：{sample['query']}")
        for rank, result in enumerate(results, start=1):
            print(f"  {rank}. score={result['score']:.4f} source={result.get('source', '未知来源')} page={result.get('page', '-')} section={result.get('section', '-')}")
        for k in args.top_k:
            all_rows[k].append(retrieval_metrics(results, sample["relevant_items"], k))
    print("\n========== RAG Retrieval Evaluation ==========")
    print(f"{'K':<8}{'Precision@K':>16}{'Recall@K':>14}{'MRR':>12}")
    for k in args.top_k:
        metrics = aggregate_metrics(all_rows[k])
        print(f"{k:<8}{metrics['precision']:>16.4f}{metrics['recall']:>14.4f}{metrics['mrr']:>12.4f}")
    print("\n========== Retrieval Error Analysis ==========")
    for item in analyze_dataset(dataset, all_results, args.top_k):
        if item["category"] == "top1_hit":
            continue
        print(f"\nID: {item['id']}\nQuery: {item['query']}\nCategory: {item['category']}\nFirst hit rank: {item['first_hit_rank']}")
        for name, hit in item["hits"].items():
            print(f"{name}: {hit}")


if __name__ == "__main__":
    main()
