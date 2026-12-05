"""LangChain tools and agent construction."""
from functools import lru_cache

from langchain.agents import create_agent
from langchain.tools import tool

from app.knowledge.context import limit_context_by_tokens
from app.langchain_version.knowledge import KnowledgeRetriever, format_context
from app.langchain_version.llm import get_chat_model


@lru_cache(maxsize=1)
def get_retriever() -> KnowledgeRetriever:
    return KnowledgeRetriever()


@tool
def get_weather(city: str) -> str:
    """查询指定城市天气，参数应为具体的城市名。"""
    weather_data = {
        "深圳": "晴天，气温 25℃，湿度 60%",
        "北京": "多云，气温 12℃，湿度 35%",
        "上海": "小雨，气温 18℃，湿度 75%",
    }
    return weather_data.get(city, "暂无天气数据")


@tool
def retrieve_information(query: str) -> str:
    """在本地知识库中检索与用户问题相关的资料。输入应为具体问题。"""
    results = get_retriever().retrieve(query, top_k=5, min_score=0.40)
    results = limit_context_by_tokens(results, max_tokens=4000)
    return format_context(results)


def create_assistant_agent():
    """Create a LangChain 1.x agent; the agent orchestrates tool selection and execution."""
    return create_agent(
        model=get_chat_model(),
        tools=[get_weather, retrieve_information],
        system_prompt=(
            "你是一个智能知识助手。优先使用知识库工具回答与本地资料相关的问题。"
            "回答必须以工具返回的资料为依据；资料不足时明确说明，不要编造。"
            """
            回答中的知识库事实必须在末尾标注编号，
            例如：'科软圣经是考研学生们的调侃。(来源: [资料1])'。
            且在该次回答的结尾,列出用到资料的详细信息,如: [资料1]-'/data/raw/科软.txt'
            未用来回答的资料无需列出.如果查询了多次资料,则自行对资料的序号重新排序,不要出现重复的序号.
            若来源为pdf且有页数的相关信息,则需要在详细信息中标明页数,
            若来源为md文件,且有章节相关信息,则需要在详细信息中标明章节。
            其他情况类似。
            """
        ),
    )
