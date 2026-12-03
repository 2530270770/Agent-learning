from app.tool.tools import ToolManager
from app.knowledge.retriever import Retriever

tool_manager = ToolManager()
retriever = Retriever()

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
    """在知识库中搜索相关知识,参数应为具体的问题"""
    results = retriever.retrieve(
        query=query,
        top_k=3,
        min_score=0.0,
    )

    return str(results)

tools_list = tool_manager.get_tools()

