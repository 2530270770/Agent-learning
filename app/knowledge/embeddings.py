import numpy as np
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from app.knowledge.query_embedding_cache import QueryEmbeddingCache

load_dotenv()


class EmbeddingModel:
    """封装 SentenceTransformer 文本向量化模型。"""
    QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-zh-v1.5",
        device: str | None = None,
        *,
        query_cache_size: int = 512,
        query_cache_enabled: bool = True,
    ):
        self.model = SentenceTransformer(model_name, device=device)
        self.query_cache = QueryEmbeddingCache(
            max_size=query_cache_size if query_cache_enabled else 0
        )

    def encode_documents(
        self, texts: list[str], *, batch_size: int = 32
    ) -> np.ndarray:
        """将知识库文档转换为向量；batch_size 控制模型内部推理批次。"""
        if not texts:
            raise ValueError("texts 不能为空")
        if batch_size <= 0:
            raise ValueError("batch_size 必须大于 0")
        vectors = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        """向量化 Query；缓存命中时返回副本，避免调用方修改缓存。"""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query 不能为空")

        def compute() -> np.ndarray:
            instructed_query = self.QUERY_INSTRUCTION + query
            vector = self.model.encode(
                [instructed_query], normalize_embeddings=True,
                convert_to_numpy=True, show_progress_bar=False,
            )
            return np.asarray(vector, dtype=np.float32)[0]

        return self.query_cache.get_or_compute(query, compute).reshape(1, -1)

    def query_cache_info(self) -> dict[str, int]:
        return self.query_cache.cache_info()

    def clear_query_cache(self, *, reset_stats: bool = True) -> None:
        self.query_cache.clear(reset_stats=reset_stats)
