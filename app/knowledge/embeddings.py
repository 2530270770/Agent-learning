
import numpy as np
from sentence_transformers import SentenceTransformer

from dotenv import load_dotenv

load_dotenv()
class EmbeddingModel:
    """封装 SentenceTransformer 文本向量化模型。"""

    QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-zh-v1.5",
        device: str | None = None,
    ):
        self.model = SentenceTransformer(
            model_name,
            device=device,
        )

    def encode_documents(
        self,
        texts: list[str],
    ) -> np.ndarray:
        """将知识库文档转换为向量。"""
        if not texts:
            raise ValueError("texts 不能为空")

        vectors = self.model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        return np.asarray(vectors, dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        """将用户查询转换为向量。"""
        if not query.strip():
            raise ValueError("query 不能为空")

        query = self.QUERY_INSTRUCTION + query

        vector = self.model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        return np.asarray(vector, dtype=np.float32)
