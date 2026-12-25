import pytest

from eval.retrieval.metrics import aggregate_metrics, retrieval_metrics


def test_retrieval_metrics_all_relevant():
    retrieved = [
        {"source": "guide.pdf", "page": 2, "score": 0.9},
        {"source": "faq.md", "section": "退款政策", "score": 0.8},
    ]
    relevant = [
        {"source": "guide.pdf", "page": 2},
        {"source": "faq.md", "section": "退款政策"},
    ]

    result = retrieval_metrics(retrieved, relevant, k=2)

    assert result["precision"] == 1.0
    assert result["precision_returned"] == 1.0
    assert result["recall"] == 1.0
    assert result["mrr"] == 1.0


def test_retrieval_metrics_miss_first_and_hit_second():
    retrieved = [
        {"source": "unrelated.txt"},
        {"source": "guide.pdf", "page": 3},
    ]
    relevant = [{"source": "guide.pdf", "page": 3}]

    result = retrieval_metrics(retrieved, relevant, k=2)

    assert result["precision"] == 0.5
    assert result["precision_returned"] == 0.5
    assert result["recall"] == 1.0
    assert result["mrr"] == 0.5


def test_retrieval_metrics_deduplicates_chunks_in_same_unit():
    retrieved = [
        {"source": "guide.pdf", "page": 2, "chunk_index": 0},
        {"source": "guide.pdf", "page": 2, "chunk_index": 1},
    ]
    relevant = [{"source": "guide.pdf", "page": 2}]

    result = retrieval_metrics(retrieved, relevant, k=2)

    assert result["precision"] == 0.5
    assert result["precision_returned"] == 1.0
    assert result["recall"] == 1.0
    assert result["mrr"] == 1.0


def test_retrieval_metrics_can_match_source_level_annotation():
    retrieved = [
        {"source": "faq.md", "section": "退款政策"},
        {"source": "faq.md", "section": "物流政策"},
    ]
    relevant = [{"source": "faq.md"}]

    result = retrieval_metrics(retrieved, relevant, k=2)

    assert result["precision"] == 1.0
    assert result["precision_returned"] == 1.0
    assert result["recall"] == 1.0
    assert result["mrr"] == 1.0


def test_retrieval_metrics_validates_arguments():
    with pytest.raises(ValueError, match="k"):
        retrieval_metrics([], [{"source": "a.txt"}], k=0)
    with pytest.raises(ValueError, match="relevant_items"):
        retrieval_metrics([], [], k=3)


def test_aggregate_metrics_uses_macro_average():
    rows = [
        {"precision": 1.0, "precision_returned": 1.0, "recall": 0.5, "mrr": 1.0},
        {"precision": 0.0, "precision_returned": 0.0, "recall": 1.0, "mrr": 0.0},
    ]

    result = aggregate_metrics(rows)

    assert result == {"precision": 0.5, "precision_returned": 0.5, "recall": 0.75, "mrr": 0.5}


def test_aggregate_metrics_rejects_empty_input():
    with pytest.raises(ValueError, match="没有可汇总"):
        aggregate_metrics([])


def test_retrieval_metrics_supports_multiple_relevant_sections():
    retrieved = [
        {"source": "guide.md", "section": "Overview"},
        {"source": "guide.md", "section": "Examples"},
        {"source": "other.md", "section": "Unrelated"},
    ]
    relevant = [
        {"source": "guide.md", "section": "Overview"},
        {"source": "guide.md", "section": "Examples"},
    ]
    result = retrieval_metrics(retrieved, relevant, k=3)
    assert result["precision"] == pytest.approx(2 / 3)
    assert result["precision_returned"] == pytest.approx(2 / 3)
    assert result["recall"] == 1.0
    assert result["mrr"] == 1.0


def test_ndcg_rewards_relevant_items_appearing_earlier():
    from eval.retrieval.metrics import ndcg_at_k

    relevant = [
        {"source": "guide.md", "section": "overview"},
        {"source": "guide.md", "section": "examples"},
    ]
    ideal = [
        {"source": "guide.md", "section": "overview"},
        {"source": "guide.md", "section": "examples"},
        {"source": "other.md", "section": "unrelated"},
    ]
    reversed_order = [
        {"source": "other.md", "section": "unrelated"},
        {"source": "guide.md", "section": "overview"},
        {"source": "guide.md", "section": "examples"},
    ]

    assert ndcg_at_k(ideal, relevant, 3) == pytest.approx(1.0)
    assert ndcg_at_k(reversed_order, relevant, 3) < 1.0


def test_ndcg_deduplicates_chunks_from_the_same_retrieval_unit():
    from eval.retrieval.metrics import ndcg_at_k

    retrieved = [
        {"source": "guide.pdf", "page": 4, "chunk_index": 1},
        {"source": "guide.pdf", "page": 4, "chunk_index": 2},
    ]
    relevant = [{"source": "guide.pdf", "page": 4}]

    assert ndcg_at_k(retrieved, relevant, 2) == pytest.approx(1.0)
