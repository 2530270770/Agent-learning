from app.tool.tools import ToolManager
from app.knowledge.retriever import Retriever

tool_manager = ToolManager()
retriever = None

def get_retriever():
    global retriever

    if retriever is None:
        retriever = Retriever()

    return retriever

# 定义实际工具函数
@tool_manager.tool
def get_weather(city: str) -> str:
    """查询指定城市天气,参数应为具体的城市名"""
    weather_data = {
        "深圳": "晴天，气温55℃，湿度60%",
        "北京": "多云，气温12℃，湿度35%",
        "上海": "小雨，气温18℃，湿度75%",
    }

    return weather_data.get(city, "暂无天气数据")

@tool_manager.tool
def retrieve_information(query: str) -> str:
    """
    在本地知识库中检索与用户问题相关的资料。

    Args:
        query: 需要检索的具体问题，建议使用完整的自然语言问题。
    """

    results = get_retriever().retrieve(
        query=query,
        top_k=3,
        min_score=0.0,
    )

    if not results:
        return "知识库中没有找到相关信息。"

    formatted_results = []

    for index, item in enumerate(results, start=1):
        formatted_results.append(
            f"资料 {index}：\n"
            f"内容：{item['content']}\n"
            f"来源：{item.get('source', '未知')}\n"
            f"相似度：{item['score']:.4f}"
        )

    return "\n\n".join(formatted_results)

tools_list = tool_manager.get_tools()

