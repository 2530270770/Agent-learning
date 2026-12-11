
import numpy as np

from app.knowledge.embeddings import EmbeddingModel


def inspect_vectors(name: str, vectors: np.ndarray) -> None:
    norms = np.linalg.norm(vectors, axis=1)

    print(f"\n========== {name} ==========")
    print(f"Shape: {vectors.shape}")
    print(f"Dtype: {vectors.dtype}")
    print(f"Norm min: {norms.min():.8f}")
    print(f"Norm max: {norms.max():.8f}")
    print(f"Norm mean: {norms.mean():.8f}")
    print(f"All finite: {np.isfinite(vectors).all()}")

    print(
        "All normalized:",
        np.allclose(norms, 1.0, atol=1e-5),
    )

def inspect_faiss():
    import numpy as np
    import faiss

    vectors = np.array([
        [1.0, 0.0],       # A
        [0.8, 0.6],       # B
        [0.0, 1.0],       # C
    ], dtype=np.float32)

    query = np.array([
        [1.0, 0.0]
    ], dtype=np.float32)

    index = faiss.IndexFlatIP(2)
    index.add(vectors)

    scores, indices = index.search(query, 3)

    print("Scores:", scores)
    print("Indices:", indices)

def main():
    embedding = EmbeddingModel()

    documents = [
        "FAISS 是一个用于向量相似度搜索的库。",
        "BGE 是一个文本 Embedding 模型。",
        "RAG 通过检索知识库增强大语言模型。",
    ]

    queries = [
        "什么是向量数据库？",
        "RAG 的作用是什么？",
    ]

    doc_vectors = embedding.encode_documents(documents)
    query_vectors = np.vstack([
        embedding.encode_query(query)
        for query in queries
    ])

    inspect_vectors("Document Vectors", doc_vectors)
    inspect_vectors("Query Vectors", query_vectors)


if __name__ == "__main__":
    main()
    inspect_faiss()
