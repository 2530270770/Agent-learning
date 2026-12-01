
"""智能文本处理任务层。

统一管理摘要、分类、关键词提取和新闻信息抽取。
"""

# from typing import TypeVar

from pydantic import BaseModel, ValidationError

from app.llm import chat_with_metrics
from app.schemas import ClassificationResult, KeywordResult, NewsInfo

# T = TypeVar("T", bound=BaseModel) #创建一个类型变量 T，并且约束它必须是 BaseModel 或其子类


class IncompleteResponseError(RuntimeError):
    """模型输出因 Token 上限而被截断。"""


class StructuredOutputError(RuntimeError):
    """模型经过一次修复后，仍未生成合法的结构化结果。"""


SUMMARY_PROMPT = """
你是一个专业的文本摘要助手。
请准确概括用户提供的文本，保留核心事实和重要信息。
不要添加原文中不存在的信息。
直接输出摘要，不要添加多余的开场白。
概括后的文本长度必须小于原文本长度的二分之一.
"""

CLASSIFY_PROMPT = """
你是一个客户反馈分类器，请将用户反馈分为以下唯一一个类别：

- 产品问题：商品质量、功能、规格、使用方法
- 订单问题：下单、支付、物流、配送、发票
- 售后问题：退换货、维修、退款、投诉处理
- 其他问题：无法归入以上类别，或信息不足

判断规则：
1. 只选择一个类别。
2. 多个问题同时出现时，选择用户最核心的诉求。
3. 信息不足时，选择“其他问题”。
4. 不要补充用户没有提供的信息。

只输出 JSON，不要 Markdown。

字段：
- category：问题类别
- confidence：置信度，范围 0 到 1
- reason：判断理由，不超过 30 字
"""

KEYWORDS_PROMPT = """
你是一个关键词提取助手。
请从用户提供的文本中提取 1 到 10 个核心关键词。
关键词应简洁、准确，能够代表文本的主要内容。
不要输出重复关键词。

只输出 JSON，不要 Markdown。
JSON 格式：
{"keywords": ["关键词1", "关键词2"]}
"""

EXTRACT_PROMPT = """
你是一个新闻信息抽取助手。
请从用户提供的新闻中提取以下信息：

- name：人物或事件主体
- time：事件发生时间，没有则为 null
- location：事件发生地点，没有则为 null
- event：事件内容，最多三句话

不要根据常识补充原文中不存在的信息。
只输出 JSON，不要 Markdown。
"""


def _request_content(messages: list[dict]) -> str:
    """请求模型并检查响应是否完整。"""

    response = chat_with_metrics(
        messages=messages,
        full_info=True,
    )

    if not response.choices:
        raise RuntimeError("模型返回了空 choices")

    choice = response.choices[0]

    if choice.finish_reason == "length":
        raise IncompleteResponseError(
            "模型输出被截断，请适当提高 max_tokens"
        )

    return choice.message.content or ""


def _structured_task[T: BaseModel](
    messages: list[dict],
    schema: type[T],
    task_name: str,
) -> T:
    """请求结构化结果，校验失败时最多修复一次。"""

    content = _request_content(messages)

    try:
        return schema.model_validate_json(content)

    except ValidationError as first_error:
        repair_messages = [
            *messages,
            {
                "role": "assistant",
                "content": content,
            },
            {
                "role": "user",
                "content": (
                    "你刚才输出的 JSON 不符合要求。\n"
                    f"校验错误：{first_error}\n"
                    "请修复 JSON，严格满足字段和类型要求。"
                    "只输出修复后的 JSON，不要解释。"
                ),
            },
        ]

        repaired_content = _request_content(repair_messages)

        try:
            return schema.model_validate_json(repaired_content)

        except ValidationError as second_error:
            raise StructuredOutputError(
                f"{task_name}结构化输出失败："
                "首次输出和一次修复后的输出均未通过校验。"
                f"\n首次错误：{first_error}"
                f"\n修复后错误：{second_error}"
            ) from second_error


def summarize(text: str) -> str:
    """生成文本摘要。"""

    messages = [
        {"role": "system", "content": SUMMARY_PROMPT},
        {"role": "user", "content": text},
    ]

    return _request_content(messages)


def classify(text: str) -> ClassificationResult:
    """对客户反馈进行分类。"""

    messages = [
        {"role": "system", "content": CLASSIFY_PROMPT},
        {"role": "user", "content": text},
    ]

    return _structured_task(
        messages,
        ClassificationResult,
        "文本分类",
    )


def extract_keywords(text: str) -> KeywordResult:
    """提取文本关键词。"""

    messages = [
        {"role": "system", "content": KEYWORDS_PROMPT},
        {"role": "user", "content": text},
    ]

    return _structured_task(
        messages,
        KeywordResult,
        "关键词提取",
    )


def extract_news(text: str) -> NewsInfo:
    """抽取新闻中的主体、时间、地点和事件。"""

    messages = [
        {"role": "system", "content": EXTRACT_PROMPT},
        {"role": "user", "content": text},
    ]

    return _structured_task(
        messages,
        NewsInfo,
        "新闻信息抽取",
    )
