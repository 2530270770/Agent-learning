"""Inspect BGE embedding norms and verify inner-product ranking semantics."""

import argparse

import faiss
import numpy as np

from app.knowledge.embeddings import EmbeddingModel
from app.knowledge.pipeline import load_and_split


def inspect_vectors(name: str, vectors: np.ndarray) -> None:
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] == 0:
        raise ValueError(f"{name} 必须是非空二维向量矩阵，实际 shape={vectors.shape}")
    norms = np.linalg.norm(vectors, axis=1)
    finite = bool(np.isfinite(vectors).all())
    normalized = bool(np.allclose(norms, 1.0, atol=1e-5))
    print(f"\n========== {name} ==========")
    print(f"Shape: {vectors.shape}")
    print(f"Dtype: {vectors.dtype}")
    print(f"Norm min/mean/max: {norms.min():.8f}/{norms.mean():.8f}/{norms.max():.8f}")
    print(f"All finite: {finite}")
    print(f"All normalized (atol=1e-5): {normalized}")
    if not finite or not normalized:
        raise ValueError(f"{name} 未通过 finite / L2 normalization 检查")


def inspect_inner_product() -> None:
    vectors = np.array([[1, 0], [0.8, 0.6], [0, 1]], dtype=np.float32)
    query = np.array([[1, 0]], dtype=np.float32)
    faiss.normalize_L2(vectors)
    faiss.normalize_L2(query)
    index = faiss.IndexFlatIP(2)
    index.add(vectors)
    scores, indices = index.search(query, 3)
    print("\n========== FAISS IndexFlatIP sanity check ==========")
    print("Scores:", scores[0].tolist())
    print("Indices:", indices[0].tolist())
    np.testing.assert_allclose(scores[0], [1.0, 0.8, 0.0], atol=1e-6)
    assert indices.tolist() == [[0, 1, 2]]


def main() -> None:
    parser = argparse.ArgumentParser(description="检查 BGE 向量范数和 FAISS 内积分数")
    parser.add_argument("--source-dir", default="data/raw/knowledge")
    parser.add_argument("--query", default="Kubernetes Service 如何选择后端 Pod？")
    parser.add_argument("--limit", type=int, default=0, help="只检查前 N 个 chunk；0 表示全部")
    args = parser.parse_args()
    if args.limit < 0:
        raise ValueError("--limit 不能小于 0")

    chunks = load_and_split(args.source_dir)
    if not chunks:
        raise ValueError(f"没有可检查的文档：{args.source_dir}")
    if args.limit:
        chunks = chunks[: args.limit]

    embedding = EmbeddingModel()
    doc_vectors = embedding.encode_documents([chunk.page_content for chunk in chunks])
    query_vectors = embedding.encode_query(args.query)
    inspect_vectors("Document Vectors", doc_vectors)
    inspect_vectors("Query Vector", query_vectors)
    inspect_inner_product()


if __name__ == "__main__":
    main()
