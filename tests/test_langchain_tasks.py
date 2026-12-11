"""Offline tests for the project's LangChain structured-output path."""
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from app.agent.tasks import structured_task
from app.schemas import ClassificationResult


class FakeModel:
    def __init__(self, responses):
        self.responses = iter(responses)

    def with_structured_output(self, schema, include_raw=False):
        assert include_raw is True
        return RunnableLambda(lambda _: next(self.responses))


def parsed_result():
    value = ClassificationResult(category="订单问题", confidence=0.9, reason="物流延迟")
    return {"raw": AIMessage(content='{"category":"订单问题"}'), "parsed": value, "parsing_error": None}


def test_structured_task_returns_parsed_schema():
    model = FakeModel([parsed_result()])
    result = structured_task("物流延迟", ClassificationResult, "分类", "文本分类", model=model)
    assert isinstance(result, ClassificationResult)
    assert result.category == "订单问题"


def test_structured_task_repairs_once_after_parse_error():
    first = {
        "raw": AIMessage(content="not json"),
        "parsed": None,
        "parsing_error": ValueError("invalid structured output"),
    }
    model = FakeModel([first, parsed_result()])
    result = structured_task("物流延迟", ClassificationResult, "分类", "文本分类", model=model)
    assert result.category == "订单问题"
