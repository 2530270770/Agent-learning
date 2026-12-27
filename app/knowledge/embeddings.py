"""BGE token counting, query embedding cache, and SentenceTransformer embeddings."""

from __future__ import annotations

from collections import OrderedDict
from functools import lru_cache
from threading import RLock
from typing import Callable

import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from tokenizers import Tokenizer

load_dotenv()

# 与 EmbeddingModel 默认模型保持一致，避免不同 Tokenizer 导致长度口径偏差。
TOKENIZER_REPO = "BAAI/bge-small-zh-v1.5"


@lru_cache(maxsize=1)  # 第一次调用时加载，后续调用直接复用
def get_tokenizer() -> Tokenizer:
    """加载并缓存与文档 Embedding 模型一致的 BGE Tokenizer。

    第一次调用时从 Hugging Face 下载 tokenizer.json，
    后续调用复用已经加载的 Tokenizer。
    """
    return Tokenizer.from_pretrained(TOKENIZER_REPO)


def count_tokens(text: str) -> int:
    """统计文本的 Token 数量；不添加特殊 Token，长度口径与 BGE 文档编码保持一致。"""
    if not text:
        return 0

    tokenizer = get_tokenizer()
    encoding = tokenizer.encode(
        text,
        add_special_tokens=False,
    )
    return len(encoding.ids)


class QueryEmbeddingCache:
    """Cache query vectors only; never cache retrieval results."""

    def __init__(self, max_size: int = 512) -> None:
        if isinstance(max_size, bool) or not isinstance(max_size, int) or max_size < 0:
            raise ValueError("max_size 必须是大于等于 0 的整数")
        self.max_size = max_size
        self._items: OrderedDict[str, np.ndarray] = OrderedDict()
        self._lock = RLock()
        self._hits = self._misses = self._evictions = 0

    def get_or_compute(self, key: str, compute: Callable[[], np.ndarray]) -> np.ndarray:
        if self.max_size == 0:
            return np.asarray(compute(), dtype=np.float32).copy()
        with self._lock:
            cached = self._items.get(key)
            if cached is not None:
                self._items.move_to_end(key)
                self._hits += 1
                return cached.copy()
            self._misses += 1
        value = np.asarray(compute(), dtype=np.float32).copy()
        with self._lock:
            existing = self._items.get(key)
            if existing is not None:
                self._items.move_to_end(key)
                return existing.copy()
            self._items[key] = value.copy()
            if len(self._items) > self.max_size:
                self._items.popitem(last=False)
                self._evictions += 1
        return value

    def cache_info(self) -> dict[str, int]:
        with self._lock:
            return {
                "max_size": self.max_size,
                "currsize": len(self._items),
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
            }

    def clear(self, *, reset_stats: bool = True) -> None:
        with self._lock:
            self._items.clear()
            if reset_stats:
                self._hits = self._misses = self._evictions = 0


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
                [instructed_query],
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            return np.asarray(vector, dtype=np.float32)[0]

        return self.query_cache.get_or_compute(query, compute).reshape(1, -1)

    def query_cache_info(self) -> dict[str, int]:
        return self.query_cache.cache_info()

    def clear_query_cache(self, *, reset_stats: bool = True) -> None:
        self.query_cache.clear(reset_stats=reset_stats)
