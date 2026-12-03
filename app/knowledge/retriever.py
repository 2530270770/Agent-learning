
from app.knowledge.VectorStore import VectorStore
from app.knowledge.embeddings import EmbeddingModel


class Retriever:
    def __init__(
        self,
        embedding_model: EmbeddingModel | None = None,
        vector_store: VectorStore | None = None,
    ):
        self.embedding_model = embedding_model if embedding_model is not None else EmbeddingModel()

        self.vector_store = vector_store if vector_store is not None else VectorStore(
            index_path="data/index/knowledge.faiss",
            meta_path="data/index/knowledge.jsonl",
        )
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> list[dict]:
        """
        根据用户问题检索相关知识片段。

        Args:
            query: 用户问题
            top_k: 最多返回多少条结果
            min_score: 最低相似度分数

        Returns:
            包含 Chunk 正文、来源、相似度分数的列表
        """
        if not query.strip():
            raise ValueError("query 不能为空")

        if top_k <= 0:
            raise ValueError("top_k 必须大于 0")

        # 第一步：将用户问题转换成向量
        query_vector = self.embedding_model.encode_query(query)

        # 第二步：使用 FAISS 检索
        results = self.vector_store.search(
            query_vec=query_vector,
            top_k=top_k,
            min_score=min_score,
        )

        return results
