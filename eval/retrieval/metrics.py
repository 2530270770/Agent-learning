"""检索指标计算。

评估粒度为来源/页码/Markdown 章节，而不是不稳定的 FAISS 内部向量编号。
相关标注可以只写 source，也可以进一步指定 page、section。
"""

from collections.abc import Sequence
from typing import Any


def _source(value: Any) -> str:
    """统一 Windows/Linux 路径分隔符，避免标注路径格式不同导致误判。"""
    return str(value or "").strip().replace("\\\\", "/").removeprefix("./")


def _matches(item: dict, relevant_items: Sequence[dict]) -> list[int]:
    """返回与检索结果匹配的相关标注下标。未标注的 page/section 不做限制。"""
    source = _source(item.get("source"))
    matched = []
    for index, relevant in enumerate(relevant_items):
        if source != _source(relevant.get("source")):
            continue
        if "page" in relevant and item.get("page") != relevant["page"]:
            continue
        if "section" in relevant and item.get("section") != relevant["section"]:
            continue
        matched.append(index)
    return matched


def _retrieval_unit_key(item: dict) -> tuple:
    """将同一来源、页码和章节内的多个 chunk 合并为一个评估单元。"""
    return (
        _source(item.get("source")),
        item.get("page"),
        item.get("section"),
    )


def retrieval_metrics(
    retrieved: Sequence[dict],
    relevant_items: Sequence[dict],
    k: int,
) -> dict[str, float]:
    """计算单条 Query 的 Precision@K、Recall@K 和 MRR。

    Precision 的分母是 Top-K 中去重后的来源/页码/章节单元数；
    Recall 的分母是人工标注的 relevant_items 数量；MRR 使用首次命中排名。
    """
    if k <= 0:
        raise ValueError("k 必须大于 0")
    if not relevant_items:
        raise ValueError("relevant_items 不能为空")

    top_results = list(retrieved[:k])
    retrieved_units: dict[tuple, bool] = {}
    matched_relevant: set[int] = set()
    reciprocal_rank = 0.0

    for rank, item in enumerate(top_results, start=1):
        matched = _matches(item, relevant_items)
        unit_key = _retrieval_unit_key(item)
        retrieved_units[unit_key] = bool(matched) or retrieved_units.get(unit_key, False)
        matched_relevant.update(matched)
        if matched and reciprocal_rank == 0.0:
            reciprocal_rank = 1.0 / rank

    relevant_retrieved_units = sum(retrieved_units.values())
    precision = (
        relevant_retrieved_units / len(retrieved_units)
        if retrieved_units
        else 0.0
    )
    recall = len(matched_relevant) / len(relevant_items)

    return {
        "precision": precision,
        "recall": recall,
        "mrr": reciprocal_rank,
    }


def aggregate_metrics(
    rows: Sequence[dict[str, float]],
) -> dict[str, float]:
    """对多条 Query 的指标做宏平均（每条 Query 权重相同）。"""
    if not rows:
        raise ValueError("没有可汇总的评估结果")

    keys = ("precision", "recall", "mrr")
    return {
        key: sum(row[key] for row in rows) / len(rows)
        for key in keys
    }
