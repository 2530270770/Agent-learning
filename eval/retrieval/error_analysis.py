
"""RAG 检索失败案例分析。"""

from collections.abc import Sequence

from eval.retrieval.metrics import _matches


def analyze_query(
    sample: dict,
    retrieved: Sequence[dict],
    top_k_values: Sequence[int] = (1, 3, 5),
) -> dict:
    """分析单条 Query 的命中情况。"""

    relevant_items = sample["relevant_items"]

    first_hit_rank = None
    matched_relevant = set()

    for rank, item in enumerate(retrieved, start=1):
        matched = _matches(item, relevant_items)

        if matched and first_hit_rank is None:
            first_hit_rank = rank

        matched_relevant.update(matched)

    missed_relevant = [
        item
        for index, item in enumerate(relevant_items)
        if index not in matched_relevant
    ]

    hits = {
        f"hit_at_{k}": (
            first_hit_rank is not None and first_hit_rank <= k
        )
        for k in top_k_values
    }

    if first_hit_rank == 1:
        category = "top1_hit"
    elif first_hit_rank is not None:
        category = "topk_only"
    else:
        category = "missed"

    return {
        "id": sample.get("id", "unknown"),
        "query": sample["query"],
        "first_hit_rank": first_hit_rank,
        "category": category,
        "hits": hits,
        "missed_relevant": missed_relevant,
    }


def analyze_dataset(
    dataset: Sequence[dict],
    retrieval_results: Sequence[Sequence[dict]],
    top_k_values: Sequence[int] = (1, 3, 5),
) -> list[dict]:
    """分析整个评估集。"""

    if len(dataset) != len(retrieval_results):
        raise ValueError("dataset 和 retrieval_results 数量不一致")

    return [
        analyze_query(sample, retrieved, top_k_values)
        for sample, retrieved in zip(dataset, retrieval_results)
    ]
