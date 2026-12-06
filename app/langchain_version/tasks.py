"""Text tasks implemented with LangChain prompts, runnables and output parsers."""
from typing import TypeVar

from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.exceptions import OutputParserException
from pydantic import BaseModel

from app.langchain_version.llm import get_chat_model
from app.schemas import ClassificationResult, KeywordResult, NewsInfo

T = TypeVar("T", bound=BaseModel)

SUMMARY_PROMPT = """你是一个专业的文本摘要助手。
请准确概括用户提供的文本，保留核心事实和重要信息，不要添加原文中不存在的信息。
直接输出摘要，不要添加多余的开场白。概括后的文本长度必须小于原文本长度的二分之一。"""
CLASSIFY_PROMPT = """你是一个客户反馈分类器，请将用户反馈分为以下唯一一个类别：
- 产品问题：商品质量、功能、规格、使用方法
- 订单问题：下单、支付、物流、配送、发票
- 售后问题：退换货、维修、退款、投诉处理
- 其他问题：无法归入以上类别，或信息不足
多个问题同时出现时，选择用户最核心的诉求；信息不足时选择“其他问题”。不要补充用户没有提供的信息。"""
KEYWORDS_PROMPT = """你是一个关键词提取助手。请从文本中提取 1 到 10 个核心关键词。
关键词应简洁准确，不要重复。"""
EXTRACT_PROMPT = """你是一个新闻信息抽取助手。请提取人物或事件主体、事件发生时间、地点和事件内容。
原文没有的信息填写 null，不要根据常识补充。"""


class StructuredOutputError(RuntimeError):
    """Structured output remained invalid after one repair attempt."""


def _structured_task2(
    text: str, 
    schema: type[T], 
    system_prompt: str, 
    task_name: str,
    model=None,
) -> T:
    model = model or get_chat_model()
    
    # 核心：绑定 schema，并开启 include_raw 以保留原始输出和错误信息
    structured_model = model.with_structured_output(
        schema, 
        include_raw=True,   # 关键：返回 {"raw": ..., "parsed": ..., "parsing_error": ...}
        # method="json_schema",  # 可选，显式指定；默认 function_calling 兼容性更好
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),  # 不再需要手动注入 {format_instructions}
        ("human", "待处理文本：\n{text}"),
    ])
    
    chain = prompt | structured_model
    result = chain.invoke({"text": text})

    if result["parsed"] is not None:
        return result["parsed"]  # 成功

    # ---- 失败修复分支 ----
    first_error = result["parsing_error"]
    raw = result["raw"].content if hasattr(result["raw"], "content") else str(result["raw"])
    
    repair_prompt = ChatPromptTemplate.from_messages([
        ("system", "你负责修复结构化输出。只输出符合要求的结果，不要解释。"),
        ("human", "原始输出：\n{raw}\n\n校验错误：\n{error}\n\n请修复。"),
    ])
    repaired = (repair_prompt | structured_model).invoke({"raw": raw, "error": str(first_error)})

    if repaired["parsed"] is not None:
        return repaired["parsed"]

    raise StructuredOutputError(
        f"{task_name}结构化输出失败：首次输出和一次修复均未通过校验。"
        f"\n首次错误：{first_error}\n修复后错误：{repaired['parsing_error']}"
    ) from repaired["parsing_error"]

def _structured_task(text: str, schema: type[T], system_prompt: str, task_name: str) -> T:
    model = get_chat_model()

    parser = PydanticOutputParser(pydantic_object=schema)
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt + "\n\n请严格遵循以下输出格式：\n{format_instructions}"),
        ("human", "待处理文本：\n{text}"),
    ])
    chain = prompt | model | StrOutputParser()
    values = {"text": text, "format_instructions": parser.get_format_instructions()}
    raw = chain.invoke(values)
    try:
        return parser.parse(raw)
    except OutputParserException as first_error:
        repair_prompt = ChatPromptTemplate.from_messages([
            ("system", "你负责修复结构化输出。只输出符合格式要求的结果，不要解释。\n{format_instructions}"),
            ("human", "原始输出：\n{raw}\n\n校验错误：\n{error}\n\n请修复。"),
        ])
        repaired = (repair_prompt | model | StrOutputParser()).invoke({
            "format_instructions": parser.get_format_instructions(),
            "raw": raw,
            "error": str(first_error),
        })
        try:
            return parser.parse(repaired)
        except OutputParserException as second_error:
            raise StructuredOutputError(
                f"{task_name}结构化输出失败：首次输出和一次修复均未通过校验。"
                f"\n首次错误：{first_error}\n修复后错误：{second_error}"
            ) from second_error


def summarize(text: str) -> str:
    prompt = ChatPromptTemplate.from_messages([
        ("system", SUMMARY_PROMPT),
        ("human", "{text}"),
    ])
    return (prompt | get_chat_model() | StrOutputParser()).invoke({"text": text})


def classify(text: str) -> ClassificationResult:
    return _structured_task(text, ClassificationResult, CLASSIFY_PROMPT, "文本分类")


def extract_keywords(text: str) -> KeywordResult:
    return _structured_task(text, KeywordResult, KEYWORDS_PROMPT, "关键词提取")


def extract_news(text: str) -> NewsInfo:
    return _structured_task(text, NewsInfo, EXTRACT_PROMPT, "新闻信息抽取")


def stream_chat(messages: list[tuple[str, str]]):
    """Yield text chunks from a LangChain message history."""
    prompt = ChatPromptTemplate.from_messages(messages)
    chain = prompt | get_chat_model(streaming=True) | StrOutputParser()
    yield from chain.stream({})
