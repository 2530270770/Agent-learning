
from collections.abc import Callable

from app.knowledge.token_counter import count_tokens


def format_retrieved_context(results: list[dict]) -> str:
    """
    将检索结果组织成带来源编号的上下文。
    """

    if not results:
        return "没有检索到相关资料。"

    contexts = []

    for index, item in enumerate(results, start=1):
        source = item.get("source", "未知来源")
        page = item.get("page")
        score = item.get("score")
        score_display = score if score is not None else "未提供"
        score_label = (
            "RRF 融合分数"
            if item.get("retriever") in {"hybrid", "hierarchical_auto_merge"}
            else "相关度分数"
        )

        location = f"来源：{source}"

        if page is not None:
            location += f"，页码：{page}"

        contexts.append(
            f"[资料{index}]\n"
            f"{location}\n"
            f"内容：\n{item['content']}\n"
            f"{score_label}：{score_display}"
        )

    return "\n\n".join(contexts)


def limit_context_by_tokens(
    results: list[dict],
    max_tokens: int = 4000,
    token_counter: Callable[[str], int] = count_tokens,
) -> list[dict]:
    """
    根据 Token 预算筛选检索结果。

    按照原始检索顺序逐个尝试加入 Chunk。
    只有加入后最终格式化文本不超过预算，才保留该 Chunk。

    注意：
    1. 统计的是最终格式化后的完整文本。
    2. 不截断 Chunk 内部内容，避免破坏代码示例。
    3. 超预算的 Chunk 会被跳过。
    """

    if max_tokens <= 0:
        raise ValueError("max_tokens 必须大于 0")

    selected_results = []

    for item in results:
        candidate_results = selected_results + [item]

        # 统计加入当前 Chunk 后的最终文本 Token 数
        candidate_context = format_retrieved_context(
            candidate_results
        )

        candidate_tokens = token_counter(candidate_context)

        if candidate_tokens <= max_tokens:
            selected_results.append(item)

    return selected_results
