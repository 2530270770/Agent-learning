"""Compare FAISS and Milvus top-k results on the same retrieval dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from app.knowledge.embeddings import EmbeddingModel
from app.rag.vector_store_factory import create_vector_store
from app.rag.vector_store_retriever import VectorStoreDenseRetriever


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="对照 FAISS / Milvus Dense Top-K")
    parser.add_argument("--dataset", default="eval/datasets/rag_qa.jsonl")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--output", default="eval/reports/faiss_milvus_comparison.json"
    )
    return parser.parse_args()


def _load_queries(path: str) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"评估集为空：{path}")
    return rows


def main() -> None:
    args = parse_args()
    if args.top_k <= 0:
        raise ValueError("--top-k 必须大于 0")

    dataset = _load_queries(args.dataset)
    embedding_model = EmbeddingModel()
    dimension = int(embedding_model.model.get_sentence_embedding_dimension())
    retrievers = {}
    try:
        for backend in ("faiss", "milvus"):
            store = create_vector_store(dimension=dimension, backend=backend)
            retrievers[backend] = VectorStoreDenseRetriever(
                store, embedding_model=embedding_model
            )

        comparisons = []
        overlap_sum = 0.0
        for item in dataset:
            query = str(item["query"])
            results = {
                backend: retriever.retrieve(query, top_k=args.top_k, min_score=None)
                for backend, retriever in retrievers.items()
            }
            ids = {
                backend: [candidate.chunk.chunk_id for candidate in result.candidates]
                for backend, result in results.items()
            }
            faiss_ids, milvus_ids = set(ids["faiss"]), set(ids["milvus"])
            denominator = max(1, min(args.top_k, max(len(faiss_ids), len(milvus_ids))))
            overlap = len(faiss_ids & milvus_ids) / denominator
            overlap_sum += overlap
            comparisons.append(
                {
                    "id": item.get("id"),
                    "query": query,
                    "faiss_chunk_ids": ids["faiss"],
                    "milvus_chunk_ids": ids["milvus"],
                    "top_k_overlap": overlap,
                }
            )

        report = {
            "dataset": args.dataset,
            "query_count": len(comparisons),
            "top_k": args.top_k,
            "embedding_dimension": dimension,
            "embedding_model": "BAAI/bge-small-zh-v1.5",
            "metric": "IP",
            "mean_top_k_overlap": overlap_sum / len(comparisons),
            "comparisons": comparisons,
        }
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"对照完成：queries={len(comparisons)}")
        print(f"Mean Top-K overlap: {report['mean_top_k_overlap']:.4f}")
        print(f"报告：{output}")
    finally:
        for retriever in retrievers.values():
            retriever.close()


if __name__ == "__main__":
    main()
