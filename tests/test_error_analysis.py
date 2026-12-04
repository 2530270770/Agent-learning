
from eval.retrieval.error_analysis import analyze_query, analyze_dataset


def test_analyze_query_top1_hit():
    sample = {
        "id": "q1",
        "query": "奖学金条件是什么？",
        "relevant_items": [{"source": "faq.txt"}],
    }

    retrieved = [
        {"source": "faq.txt", "score": 0.9},
        {"source": "other.pdf", "score": 0.8},
    ]

    result = analyze_query(sample, retrieved)

    assert result["category"] == "top1_hit"
    assert result["first_hit_rank"] == 1
    assert result["hits"]["hit_at_1"] is True


def test_analyze_query_topk_only():
    sample = {
        "id": "q2",
        "query": "主定理是什么？",
        "relevant_items": [{"source": "guide.pdf", "page": 2}],
    }

    retrieved = [
        {"source": "other.pdf", "page": 1},
        {"source": "guide.pdf", "page": 2},
    ]

    result = analyze_query(sample, retrieved)

    assert result["category"] == "topk_only"
    assert result["first_hit_rank"] == 2
    assert result["hits"]["hit_at_1"] is False
    assert result["hits"]["hit_at_3"] is True


def test_analyze_query_completely_missed():
    sample = {
        "id": "q3",
        "query": "问题",
        "relevant_items": [{"source": "guide.pdf", "page": 2}],
    }

    retrieved = [{"source": "other.pdf", "page": 1}]

    result = analyze_query(sample, retrieved)

    assert result["category"] == "missed"
    assert result["first_hit_rank"] is None
    assert len(result["missed_relevant"]) == 1


def test_analyze_dataset():
    dataset = [
        {
            "id": "q1",
            "query": "问题1",
            "relevant_items": [{"source": "a.txt"}],
        }
    ]

    retrieved = [[{"source": "a.txt"}]]

    results = analyze_dataset(dataset, retrieved)

    assert len(results) == 1
    assert results[0]["category"] == "top1_hit"
