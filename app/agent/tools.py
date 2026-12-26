"""LangChain tool definitions. Tools delegate business work to application services."""

from langchain.tools import tool
from langchain_tavily import TavilySearch

from app.config import settings
from app.rag.factory import get_reranked_hierarchical_retriever
from app.rag.service import RAGService
from app.safe.get_json import safe_get_json


_tavily_search = TavilySearch(
    max_results=5,
    tavily_api_key=settings.tavily_api_key,
    topic="general",
    search_depth="basic",
    include_answer=False,
    include_raw_content=False,
)


def _tool_error_message(tool_name: str, exc: Exception) -> str:
    """Turn an infrastructure/tool exception into ordinary tool output.

    LangGraph can then create the matching ToolMessage for the model's
    tool_call_id instead of leaving an unresolved assistant tool call.
    """
    return f"{tool_name} 执行失败：{type(exc).__name__}: {exc}"


@tool
def web_search(query: str) -> str:
    """搜索互联网公开资料，获取最新消息和知识库之外的信息。"""
    try:
        result = _tavily_search.invoke({"query": query})
        return result if isinstance(result, str) else str(result)
    except Exception as exc:
        return _tool_error_message("web_search", exc)


@tool
def get_weather(city: str, future: int = 1) -> str:
    """查询指定城市的天气预报。future 为从今天起的天数，范围 1~16。"""
    if not 1 <= future <= 16:
        return "future 必须在 1~16 之间"

    geo_url = "https://geocoding-api.open-meteo.com/v1/search"
    try:
        geo = safe_get_json(geo_url, {"name": city, "count": 1, "language": "zh"})
        if (
            not geo.get("results")
            and any("\\u4e00" <= char <= "\\u9fff" for char in city)
            and not city.endswith("市")
        ):
            city = f"{city}市"
            geo = safe_get_json(geo_url, {"name": city, "count": 1, "language": "zh"})
        if not geo.get("results"):
            return f"没有找到城市：{city}"

        location = geo["results"][0]
        weather = safe_get_json(
            "https://api.open-meteo.com/v1/forecast",
            {
                "latitude": location["latitude"],
                "longitude": location["longitude"],
                "daily": [
                    "weather_code", "temperature_2m_max", "temperature_2m_min",
                    "precipitation_probability_max", "precipitation_sum",
                    "wind_speed_10m_max",
                ],
                "forecast_days": future,
                "timezone": "auto",
            },
        )
        daily = weather["daily"]
        forecast = {key: values[future - 1] for key, values in daily.items()}
        return str({"city": city, "date": forecast["time"], "forecast": forecast})
    except Exception as exc:
        return _tool_error_message(f"get_weather({city})", exc)


@tool
def retrieve_information(query: str) -> str:
    """使用三级分层 Hybrid Retrieval + Cross-Encoder Reranker 检索内部资料。"""
    try:
        retriever = get_reranked_hierarchical_retriever()
        return RAGService(retriever=retriever).retrieve_context(
            query, top_k=5, min_score=0.40, max_tokens=10000
        )
    except Exception as exc:
        return _tool_error_message("retrieve_information", exc)
