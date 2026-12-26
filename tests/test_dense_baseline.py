"""Numerical sanity checks for normalized vectors and FAISS inner product."""
import faiss
import numpy as np
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


def test_l2_normalized_inner_product_equals_cosine_similarity_and_descends():
    documents = np.array([[1.0, 0.0], [0.8, 0.6], [0.0, 1.0]], dtype=np.float32)
    query = np.array([[1.0, 0.0]], dtype=np.float32)
    faiss.normalize_L2(documents)
    faiss.normalize_L2(query)
    index = faiss.IndexFlatIP(2)
    index.add(documents)
    scores, indices = index.search(query, 3)
    assert indices.tolist() == [[0, 1, 2]]
    np.testing.assert_allclose(scores[0], [1.0, 0.8, 0.0], atol=1e-6)
    np.testing.assert_allclose(scores[0], documents @ query[0], atol=1e-6)


def test_langchain_faiss_wrapper_returns_descending_raw_inner_product():
    class FixedEmbeddings(Embeddings):
        vectors = {
            "best": [1.0, 0.0],
            "middle": [0.8, 0.6],
            "last": [0.0, 1.0],
        }

        def embed_documents(self, texts):
            return [self.vectors[text] for text in texts]

        def embed_query(self, text):
            return [1.0, 0.0]

    docs = [Document(page_content=name, metadata={"name": name}) for name in ("best", "middle", "last")]
    store = FAISS.from_documents(
        docs,
        FixedEmbeddings(),
        normalize_L2=False,
        distance_strategy=__import__(
            "langchain_community.vectorstores.utils",
            fromlist=["DistanceStrategy"],
        ).DistanceStrategy.MAX_INNER_PRODUCT,
    )
    pairs = store.similarity_search_with_score("query", k=3)
    assert [doc.page_content for doc, _ in pairs] == ["best", "middle", "last"]
    np.testing.assert_allclose([score for _, score in pairs], [1.0, 0.8, 0.0], atol=1e-6)


def test_embedding_model_returns_unit_norm_vectors():
    from app.knowledge.embeddings import EmbeddingModel

    class FakeSentenceTransformer:
        def encode(self, texts, **kwargs):
            vectors = np.array([[3.0, 4.0]] * len(texts), dtype=np.float32)
            if kwargs.get("normalize_embeddings"):
                vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
            return vectors

    from app.knowledge.query_embedding_cache import QueryEmbeddingCache

    # __new__ 绕过 __init__，因此需要显式初始化 encode_query 依赖的缓存。
    model = EmbeddingModel.__new__(EmbeddingModel)
    model.model = FakeSentenceTransformer()
    model.query_cache = QueryEmbeddingCache(max_size=8)
    docs = model.encode_documents(["doc one", "doc two"])
    query = model.encode_query("test query")
    np.testing.assert_allclose(np.linalg.norm(docs, axis=1), [1.0, 1.0])
    np.testing.assert_allclose(np.linalg.norm(query, axis=1), [1.0])
    assert docs.dtype == np.float32 and query.dtype == np.float32
