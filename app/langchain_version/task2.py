"""Structured-output tasks implemented with LangChain's with_structured_output.

Compared with tasks.py (PydanticOutputParser), this module delegates structured
response handling to ChatOpenAI.with_structured_output(method="json_schema").
The Pydantic model is passed directly to LangChain; no manual JSON parsing or
direct OpenAI SDK call is needed here.
"""
from pydantic import BaseModel

from app.langchain_version.llm import get_chat_model
from app.schemas import ClassificationResult, KeywordResult, NewsInfo

SYSTEM_PROMPTS = {
    "classify": """你是一个客户反馈分类器，请将用户反馈分为以下唯一一个类别：
- 产品问题：商品质量、功能、规格、使用方法
- 订单问题：下单、支付、物流、配送、发票
- 售后问题：退换货、维修、退款、投诉处理
- 其他问题：无法归入以上类别，或信息不足
多个问题同时出现时，选择用户最核心的诉求；信息不足时选择“其他问题”。
confidence 必须在 0 到 1 之间，reason 简要说明分类依据，不超过 30 个字符。
不要补充用户没有提供的信息。""",
    "keywords": """你是一个关键词提取助手。请从文本中提取 1 到 10 个核心关键词。
关键词应简洁准确，不要重复，每个关键词不超过 30 个字符。""",
    "news": """你是一个新闻信息抽取助手。请提取人物或事件主体、事件发生时间、
地点和事件内容。原文没有的信息填写 null，不要根据常识补充。""",
}


class StructuredOutputError(RuntimeError):
    """The model response could not be converted to the requested Pydantic schema."""


def _structured_task(text: str, schema: type[BaseModel], system_prompt: str, task_name: str):
    """Invoke a LangChain structured-output runnable and return its Pydantic object."""
    if not text or not text.strip():
        raise ValueError("输入文本不能为空")

    # ChatOpenAI translates this into the provider's response_format=json_schema
    # request. Passing a Pydantic class lets LangChain build the schema and parse
    # the model response back into that Pydantic class.
    structured_model = get_chat_model().with_structured_output(
        schema,
        method="json_schema",
    )

    try:
        return structured_model.invoke([
            ("system", system_prompt),
            ("human", text),
        ])
    except Exception as exc:
        # Do not hide connection/provider errors as schema errors.
        from langchain_core.exceptions import OutputParserException
        from pydantic import ValidationError

        if isinstance(exc, (OutputParserException, ValidationError)):
            raise StructuredOutputError(
                f"{task_name}结构化输出失败：模型结果未通过 {schema.__name__} 校验。"
                f"\n原因：{exc}"
            ) from exc
        raise


def classify(text: str) -> ClassificationResult:
    """Classify customer feedback and return a validated Pydantic object."""
    return _structured_task(
        text, ClassificationResult, SYSTEM_PROMPTS["classify"], "文本分类"
    )


def extract_keywords(text: str) -> KeywordResult:
    """Extract 1-10 concise keywords and return a validated Pydantic object."""
    return _structured_task(
        text, KeywordResult, SYSTEM_PROMPTS["keywords"], "关键词提取"
    )


def extract_news(text: str) -> NewsInfo:
    """Extract news fields and return a validated Pydantic object."""
    return _structured_task(
        text, NewsInfo, SYSTEM_PROMPTS["news"], "新闻信息抽取"
    )
