def format_retrieved_context(results: list[dict]) -> str:
    """将检索结果组织成带来源编号的上下文。"""

    if not results:
        return "没有检索到相关资料。"

    contexts = []

    for index, item in enumerate(results, start=1):
        source = item.get("source", "未知来源")
        page = item.get("page")
        score = item.get("score","")
        location = f"来源：{source}"

        if page is not None:
            location += f"，页码：{page}"

        contexts.append(
            f"[资料{index}]\n"
            f"{location}\n"
            f"内容：\n{item['content']}"
            f"相关度分数: {score}"
        )

    return "\n\n".join(contexts)