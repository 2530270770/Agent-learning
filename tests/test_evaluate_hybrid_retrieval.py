import pytest

from scripts.evaluate_hybrid_retrieval import compare_dense_hybrid, percentile, summarize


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
