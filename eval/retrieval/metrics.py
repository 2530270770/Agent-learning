"""检索指标计算。

评估粒度为来源/页码/Markdown 章节，而不是不稳定的 FAISS 内部向量编号。
同一评估单元中的多个 chunk 去重；Precision@K 使用固定 K 作分母，
另提供 Precision@Returned 观察实际返回单元的纯度。
"""
from collections.abc import Sequence
from typing import Any


def _source(value: Any) -> str:
    """统一 Windows/Linux 路径分隔符，避免标注路径格式不同导致误判。"""
    return str(value or "").strip().replace("\\", "/").removeprefix("./")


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
    return (_source(item.get("source")), item.get("page"), item.get("section"))


def retrieval_metrics(
    retrieved: Sequence[dict],
    relevant_items: Sequence[dict],
    k: int,
) -> dict[str, float]:
    """计算单条 Query 的 Precision@K、Precision@Returned、Recall@K 和 MRR。

    Precision@K = Top-K 中命中的去重评估单元数 / K。
    Precision@Returned = 命中的去重评估单元数 / 实际返回的去重评估单元数。
    Recall@K 的分母是标注 relevant_items 数量；MRR 使用首次命中的 chunk 排名。
    """
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k 必须是正整数")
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
    precision_at_k = relevant_retrieved_units / k
    precision_returned = (
        relevant_retrieved_units / len(retrieved_units) if retrieved_units else 0.0
    )
    recall = len(matched_relevant) / len(relevant_items)

    return {
        "precision": precision_at_k,
        "precision_returned": precision_returned,
        "recall": recall,
        "mrr": reciprocal_rank,
    }


def ndcg_at_k(
    retrieved: Sequence[dict],
    relevant_items: Sequence[dict],
    k: int,
) -> float:
    """Compute binary nDCG@K, counting each source/page/section unit once."""
    import math

    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k 必须是正整数")
    if not relevant_items:
        raise ValueError("relevant_items 不能为空")

    seen_units: set[tuple] = set()
    dcg = 0.0
    for rank, item in enumerate(retrieved[:k], start=1):
        unit = _retrieval_unit_key(item)
        if unit in seen_units:
            continue
        seen_units.add(unit)
        if _matches(item, relevant_items):
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(len(relevant_items), k)
    ideal_dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_hits + 1)
    )
    return dcg / ideal_dcg if ideal_dcg else 0.0


def aggregate_metrics(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    """对多条 Query 的指标做宏平均（每条 Query 权重相同）。"""
    if not rows:
        raise ValueError("没有可汇总的评估结果")
    keys = ("precision", "precision_returned", "recall", "mrr")
    return {key: sum(row[key] for row in rows) / len(rows) for key in keys}



def parent_context_retrieval_metrics(
    retrieved: Sequence[dict],
    relevant_items: Sequence[dict],
    k: int,
) -> dict[str, float]:
    """Evaluate whether returned chunks structurally contain annotated sections.

    L3 must match the annotated section exactly. An L2 parent covers a target
    section when its section path is an ancestor of that target. An L1 root
    covers annotated sections from the same source document. This is a
    structural containment proxy, not semantic verification of answer text.
    """
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k 必须是正整数")
    if not relevant_items:
        raise ValueError("relevant_items 不能为空")

    def covered_indices(item: dict) -> list[int]:
        source = _source(item.get("source"))
        try:
            level = int(item.get("chunk_level") or 3)
        except (TypeError, ValueError):
            level = 3
        item_section = str(item.get("section_path") or item.get("section") or "").strip()
        matched: list[int] = []
        for index, relevant in enumerate(relevant_items):
            if source != _source(relevant.get("source")):
                continue
            target_section = str(relevant.get("section") or "").strip()
            if "page" in relevant and level == 3 and item.get("page") != relevant["page"]:
                continue
            if level <= 1:
                matched.append(index)
            elif level == 2:
                if not target_section or not item_section:
                    continue
                if target_section == item_section or target_section.startswith(item_section + " > "):
                    matched.append(index)
            else:
                # L3 chunks may expose their exact Markdown heading as
                # section_path (the hierarchical schema) rather than section
                # (the flat-retrieval schema). Keep exact-match semantics.
                item_exact_section = str(
                    item.get("section_path") or item.get("section") or ""
                ).strip()
                if "page" in relevant and item.get("page") != relevant["page"]:
                    continue
                if target_section and item_exact_section == target_section:
                    matched.append(index)
        return matched

    top_results = list(retrieved[:k])
    retrieved_units: dict[tuple, bool] = {}
    matched_relevant: set[int] = set()
    reciprocal_rank = 0.0
    for rank, item in enumerate(top_results, start=1):
        matched = covered_indices(item)
        unit_key = _retrieval_unit_key(item)
        retrieved_units[unit_key] = bool(matched) or retrieved_units.get(unit_key, False)
        matched_relevant.update(matched)
        if matched and reciprocal_rank == 0.0:
            reciprocal_rank = 1.0 / rank

    hit_units = sum(retrieved_units.values())
    return {
        "precision": hit_units / k,
        "precision_returned": hit_units / len(retrieved_units) if retrieved_units else 0.0,
        "recall": len(matched_relevant) / len(relevant_items),
        "mrr": reciprocal_rank,
    }
