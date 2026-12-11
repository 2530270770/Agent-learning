"""Text-processing tasks composed with LangChain LCEL and structured output."""
from typing import TypeVar

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from pydantic import BaseModel

from app.agent.llm import get_chat_model
from app.schemas import ClassificationResult, KeywordResult, NewsInfo

T = TypeVar("T", bound=BaseModel)

SUMMARY_PROMPT = "你是一个专业的文本摘要助手。请准确概括用户提供的文本，保留核心事实，不要添加原文中不存在的信息，直接输出摘要。"
CLASSIFY_PROMPT = "你是一个客户反馈分类器。将反馈分为产品问题、订单问题、售后问题、其他问题之一；多个问题同时出现时选择最核心诉求，信息不足时选择其他问题，不要补充原文没有的信息。"
KEYWORDS_PROMPT = "你是一个关键词提取助手。从文本中提取 1 到 10 个简洁、准确且不重复的核心关键词。"
EXTRACT_PROMPT = "你是一个新闻信息抽取助手。提取事件主体、时间、地点和事件内容；原文没有的信息填写 null，不要根据常识补充。"


class StructuredOutputError(RuntimeError):
    """Raised when structured output and its single repair attempt both fail."""


def structured_task(text: str, schema: type[T], system_prompt: str, task_name: str, model=None) -> T:
    model = model or get_chat_model()
    structured_model = model.with_structured_output(schema, include_raw=True)
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "待处理文本：\n{text}"),
    ])
    result = (prompt | structured_model).invoke({"text": text})
    if result["parsed"] is not None:
        return result["parsed"]

    first_error = result["parsing_error"]
    raw_message = result["raw"]
    raw = raw_message.content if hasattr(raw_message, "content") else str(raw_message)
    repair_prompt = ChatPromptTemplate.from_messages([
        ("system", "你负责修复结构化输出。只输出符合 schema 的结果，不要解释。"),
        ("human", "原始输出：\n{raw}\n\n校验错误：\n{error}\n\n请修复。"),
    ])
    repaired = (repair_prompt | structured_model).invoke({"raw": raw, "error": str(first_error)})
    if repaired["parsed"] is not None:
        return repaired["parsed"]
    raise StructuredOutputError(
        f"{task_name}结构化输出失败：首次输出和一次修复均未通过校验。"
        f"\n首次错误：{first_error}\n修复后错误：{repaired['parsing_error']}"
    ) from repaired["parsing_error"]


def summarize(text: str) -> str:
    prompt = ChatPromptTemplate.from_messages([("system", SUMMARY_PROMPT), ("human", "{text}")])
    return (prompt | get_chat_model() | StrOutputParser()).invoke({"text": text})


def classify(text: str) -> ClassificationResult:
    return structured_task(text, ClassificationResult, CLASSIFY_PROMPT, "文本分类")


def extract_keywords(text: str) -> KeywordResult:
    return structured_task(text, KeywordResult, KEYWORDS_PROMPT, "关键词提取")


def extract_news(text: str) -> NewsInfo:
    return structured_task(text, NewsInfo, EXTRACT_PROMPT, "新闻信息抽取")


def stream_chat(messages: list[tuple[str, str]]):
    prompt = ChatPromptTemplate.from_messages(messages)
    chain = prompt | get_chat_model(streaming=True) | StrOutputParser()
    yield from chain.stream({})
