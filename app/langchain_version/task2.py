"""Structured-output tasks implemented with the OpenAI response_format parameter.

This module intentionally sits beside tasks.py:
- tasks.py demonstrates prompt instructions + LangChain PydanticOutputParser.
- task2.py demonstrates API-level JSON mode + local Pydantic validation.

JSON mode guarantees JSON syntax, not that the returned object matches our schema.
Pydantic validation remains necessary.
"""
import json
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from app.config import settings
from app.llm import client
from app.schemas import ClassificationResult, KeywordResult, NewsInfo

T = TypeVar("T", bound=BaseModel)


class StructuredOutputError(RuntimeError):
    """The model returned JSON that does not satisfy the requested schema."""


def _response_format_task(
    text: str,
    schema: type[T],
    system_prompt: str,
    task_name: str,
) -> T:
    """Call Chat Completions in JSON mode, then validate with Pydantic."""
    if not text or not text.strip():
        raise ValueError("输入文本不能为空")

    response = client.chat.completions.create(
        model=settings.llm_model,
        messages=[
            {
                "role": "system",
                "content": (
                    system_prompt
                    + "\n请只返回一个 JSON 对象，不要使用 Markdown 代码块或添加解释。"
                    + "\n返回对象必须符合以下 JSON Schema：\n"
                    + json.dumps(schema.model_json_schema(), ensure_ascii=False)
                ),
            },
            {"role": "user", "content": text},
        ],
        temperature=0.2,
        max_tokens=1024,
        # JSON mode: constrain the response to valid JSON syntax.
        response_format={"type": "json_object"},
        extra_body={
            "thinking": {
                "type": "enabled" if settings.llm_thinking_enabled else "disabled"
            }
        },
    )

    message = response.choices[0].message
    raw = message.content
    if not raw:
        raise StructuredOutputError(f"{task_name}失败：模型没有返回 JSON 内容")

    try:
        return schema.model_validate_json(raw)
    except ValidationError as exc:
        raise StructuredOutputError(
            f"{task_name}失败：模型返回了 JSON，但字段或字段值未通过 Pydantic 校验。"
            f"\n校验错误：{exc}"
            f"\n原始输出：{raw}"
        ) from exc


def classify(text: str) -> ClassificationResult:
    """Classify customer feedback and return a validated Pydantic object."""
    prompt = """你是一个客户反馈分类器，请将用户反馈分为以下唯一一个类别：
- 产品问题：商品质量、功能、规格、使用方法
- 订单问题：下单、支付、物流、配送、发票
- 售后问题：退换货、维修、退款、投诉处理
- 其他问题：无法归入以上类别，或信息不足
多个问题同时出现时，选择用户最核心的诉求；信息不足时选择“其他问题”。
confidence 必须在 0 到 1 之间，reason 简要说明分类依据，不超过 30 个字符。
不要补充用户没有提供的信息。"""
    return _response_format_task(text, ClassificationResult, prompt, "文本分类")


def extract_keywords(text: str) -> KeywordResult:
    """Extract 1-10 concise keywords."""
    prompt = """你是一个关键词提取助手。请从文本中提取 1 到 10 个核心关键词。
关键词应简洁准确，不要重复，每个关键词不超过 30 个字符。"""
    return _response_format_task(text, KeywordResult, prompt, "关键词提取")


def extract_news(text: str) -> NewsInfo:
    """Extract news fields; use null when the source does not provide a value."""
    prompt = """你是一个新闻信息抽取助手。请提取人物或事件主体、事件发生时间、
地点和事件内容。原文没有的信息填写 null，不要根据常识补充。"""
    return _response_format_task(text, NewsInfo, prompt, "新闻信息抽取")
