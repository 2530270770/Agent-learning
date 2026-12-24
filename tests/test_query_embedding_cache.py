import numpy as np
import pytest
from app.knowledge.query_embedding_cache import QueryEmbeddingCache


def test_cache_hit_returns_copy_and_does_not_recompute():
    cache = QueryEmbeddingCache(max_size=2)
    calls = []
    def compute():
        calls.append(1)
        return np.array([1.0, 2.0], dtype=np.float32)
    first = cache.get_or_compute("q", compute)
    first[0] = 999
    second = cache.get_or_compute("q", compute)
    assert second.tolist() == [1.0, 2.0]
    assert len(calls) == 1
    assert cache.cache_info()["hits"] == 1
    assert cache.cache_info()["misses"] == 1


def test_lru_eviction_removes_least_recently_used_key():
    cache = QueryEmbeddingCache(max_size=2)
    cache.get_or_compute("a", lambda: np.array([1]))
    cache.get_or_compute("b", lambda: np.array([2]))
    cache.get_or_compute("a", lambda: np.array([9]))
    cache.get_or_compute("c", lambda: np.array([3]))
    assert cache.cache_info()["evictions"] == 1
    assert cache.cache_info()["currsize"] == 2
    calls = []
    cache.get_or_compute("a", lambda: calls.append("a") or np.array([4]))
    cache.get_or_compute("b", lambda: calls.append("b") or np.array([5]))
    assert calls == ["b"]


def test_zero_capacity_disables_storage():
    cache = QueryEmbeddingCache(max_size=0)
    calls = []
    for _ in range(2):
        cache.get_or_compute("q", lambda: calls.append(1) or np.array([1]))
    assert len(calls) == 2
    assert cache.cache_info()["currsize"] == 0


@pytest.mark.parametrize("size", [-1, True, 1.5])
def test_invalid_capacity_is_rejected(size):
    with pytest.raises(ValueError):
        QueryEmbeddingCache(max_size=size)
