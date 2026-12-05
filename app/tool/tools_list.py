from app.tool.tools import ToolManager
from app.knowledge.retriever import Retriever
from app.knowledge.context import (
    format_retrieved_context,
    limit_context_by_tokens,
)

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
        query: 需要检索的具体问题。
    """

    # 第一步：执行向量检索
    results = get_retriever().retrieve(
        query=query,
        top_k=5,
        min_score=0.40,
    )

    # 第二步：按照 Token 预算筛选 Chunk
    results = limit_context_by_tokens(
        results=results,
        max_tokens=4000,
    )

    # 第三步：格式化最终结果
    return format_retrieved_context(results)

