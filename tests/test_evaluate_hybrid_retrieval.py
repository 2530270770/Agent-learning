import pytest

from scripts.evaluate_hybrid_retrieval import (
    compare_dense_hybrid,
    percentile,
    summarize,
    summarize_candidate_counts,
)


def test_percentile_interpolates():
    assert percentile([0.2, 0.4, 0.6, 0.8], 0.5) == pytest.approx(0.5)
    assert percentile([], 0.5) is None


def test_summarize_empty_values():
    assert summarize([])["median"] is None


def test_compare_reports_absolute_and_relative_gain():
    results = {
        "dense": {"metrics": {"3": {"precision": .4, "precision_returned": .6, "recall": .5, "mrr": .3}}},
        "hybrid": {"metrics": {"3": {"precision": .5, "precision_returned": .75, "recall": .7, "mrr": .45}}},
    }
    row = compare_dense_hybrid(results, [3])["3"]["recall"]
    assert row["absolute_delta"] == pytest.approx(.2)
    assert row["relative_improvement_percent"] == pytest.approx(40)


def test_relative_gain_is_undefined_for_zero_baseline():
    results = {
        "dense": {"metrics": {"1": {"precision": 0, "precision_returned": 0, "recall": 0, "mrr": 0}}},
        "hybrid": {"metrics": {"1": {"precision": .5, "precision_returned": 1, "recall": .5, "mrr": .5}}},
    }
    assert compare_dense_hybrid(results, [1])["1"]["recall"]["relative_improvement_percent"] is None


def test_candidate_pool_statistics_report_union_overlap_and_ratio():
    summary = summarize_candidate_counts([
        {"dense_candidate_count": 4, "sparse_candidate_count": 4, "unique_candidate_count": 6},
        {"dense_candidate_count": 2, "sparse_candidate_count": 3, "unique_candidate_count": 4},
    ])
    assert summary["dense_candidate_count"]["mean"] == pytest.approx(3)
    assert summary["unique_candidate_count"]["mean"] == pytest.approx(5)
    assert summary["overlap_count"]["mean"] == pytest.approx(1.5)
    assert summary["mean_overlap_ratio"] == pytest.approx((2 / 8 + 1 / 5) / 2)
