from types import SimpleNamespace

import pytest

from scripts.evaluate_hybrid_retrieval import (
    candidate_counts_for_result,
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
        {"dense_candidate_count": 4, "sparse_candidate_count": 4, "unique_candidate_count": 6, "overlap_count": 2},
        {"dense_candidate_count": 2, "sparse_candidate_count": 3, "unique_candidate_count": 4, "overlap_count": 1},
    ])
    assert summary["dense_candidate_count"]["mean"] == pytest.approx(3)
    assert summary["unique_candidate_count"]["mean"] == pytest.approx(5)
    assert summary["overlap_count"]["mean"] == pytest.approx(1.5)
    assert summary["mean_overlap_ratio"] == pytest.approx((2 / 8 + 1 / 5) / 2)



def _retrieval_result(candidate_count, *, parameters=None, trace_count=None):
    return SimpleNamespace(
        candidates=[object() for _ in range(candidate_count)],
        trace=SimpleNamespace(
            parameters=parameters or {},
            candidate_count=candidate_count if trace_count is None else trace_count,
        ),
    )


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("dense", {
            "dense_candidate_count": 5,
            "sparse_candidate_count": 0,
            "unique_candidate_count": 5,
            "overlap_count": None,
        }),
        ("sparse", {
            "dense_candidate_count": 0,
            "sparse_candidate_count": 4,
            "unique_candidate_count": 4,
            "overlap_count": None,
        }),
    ],
)
def test_single_retriever_candidate_counts_do_not_claim_overlap(mode, expected):
    result = _retrieval_result(5 if mode == "dense" else 4)
    assert candidate_counts_for_result(mode, result) == expected


def test_single_retriever_candidate_summary_marks_overlap_not_applicable():
    rows = [
        candidate_counts_for_result("dense", _retrieval_result(5)),
        candidate_counts_for_result("dense", _retrieval_result(3)),
    ]
    summary = summarize_candidate_counts(rows)
    assert summary["dense_candidate_count"]["mean"] == pytest.approx(4)
    assert summary["sparse_candidate_count"]["mean"] == 0
    assert summary["unique_candidate_count"]["mean"] == pytest.approx(4)
    assert summary["overlap_count"] == {
        "count": 0, "mean": None, "min": None, "max": None,
    }
    assert summary["mean_overlap_ratio"] is None


def test_hybrid_candidate_counts_calculate_real_overlap():
    result = _retrieval_result(
        7,
        parameters={
            "dense_candidate_count": 5,
            "sparse_candidate_count": 6,
            "unique_candidate_count": 7,
        },
        trace_count=7,
    )
    assert candidate_counts_for_result("hybrid", result) == {
        "dense_candidate_count": 5,
        "sparse_candidate_count": 6,
        "unique_candidate_count": 7,
        "overlap_count": 4,
    }


def test_hybrid_candidate_counts_reject_impossible_negative_overlap():
    result = _retrieval_result(
        5,
        parameters={
            "dense_candidate_count": 2,
            "sparse_candidate_count": 2,
            "unique_candidate_count": 5,
        },
        trace_count=5,
    )
    with pytest.raises(ValueError, match="Invalid Hybrid candidate statistics"):
        candidate_counts_for_result("hybrid", result)
