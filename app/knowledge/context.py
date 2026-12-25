from collections.abc import Callable

from app.knowledge.token_counter import count_tokens


def format_retrieved_context(results: list[dict]) -> str:
    """将检索结果组织成带来源编号的上下文，并区分各阶段分数。"""
    if not results:
        return "没有检索到相关资料。"

    contexts = []
    for index, item in enumerate(results, start=1):
        source = item.get("source", "未知来源")
        page = item.get("page")
        location = f"来源：{source}"
        if page is not None:
            location += f"，页码：{page}"

        rerank_score = item.get("rerank_score")
        rrf_score = item.get("rrf_score")
        if rerank_score is not None:
            score_details = [f"Reranker 相关性分数：{rerank_score}"]
            if rrf_score is not None:
                score_details.append(f"RRF 融合分数：{rrf_score}")
            if item.get("retrieval_rank") is not None:
                score_details.append(f"精排前排名：{item['retrieval_rank']}")
        else:
            score = item.get("score")
            score_display = score if score is not None else "未提供"
            score_label = (
                "RRF 融合分数"
                if item.get("retriever") in {"hybrid", "hierarchical_auto_merge"}
                else "相关度分数"
            )
            score_details = [f"{score_label}：{score_display}"]

        contexts.append(
            f"[资料{index}]\n"
            f"{location}\n"
            f"内容：\n{item['content']}\n"
            + "\n".join(score_details)
        )

    return "\n\n".join(contexts)


def limit_context_by_tokens(
    results: list[dict],
    max_tokens: int = 4000,
    token_counter: Callable[[str], int] = count_tokens,
) -> list[dict]:
    """按最终格式化文本的 Token 数限制上下文，不截断 Chunk 内容。"""
    if max_tokens <= 0:
        raise ValueError("max_tokens 必须大于 0")

    selected_results = []
    for item in results:
        candidate_results = selected_results + [item]
        candidate_context = format_retrieved_context(candidate_results)
        if token_counter(candidate_context) <= max_tokens:
            selected_results.append(item)

    return selected_results
