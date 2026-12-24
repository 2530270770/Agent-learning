"""Thread-safe bounded LRU cache for query embeddings."""
from __future__ import annotations
from collections import OrderedDict
from threading import RLock
from typing import Callable
import numpy as np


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
            return {"max_size": self.max_size, "currsize": len(self._items),
                    "hits": self._hits, "misses": self._misses,
                    "evictions": self._evictions}

    def clear(self, *, reset_stats: bool = True) -> None:
        with self._lock:
            self._items.clear()
            if reset_stats:
                self._hits = self._misses = self._evictions = 0
