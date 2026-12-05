"""Offline tests for LangChain's with_structured_output task helpers."""
import pytest

from app.langchain_version import task2
from app.schemas import ClassificationResult


class FakeStructuredRunnable:
    def __init__(self, result):
        self.result = result
        self.messages = None

    def invoke(self, messages):
        self.messages = messages
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class FakeChatModel:
    def __init__(self, runnable):
        self.runnable = runnable
        self.schema = None
        self.method = None

    def with_structured_output(self, schema, *, method):
        self.schema = schema
        self.method = method
        return self.runnable


def test_classify_uses_langchain_json_schema_and_returns_pydantic(monkeypatch):
    expected = ClassificationResult(
        category="订单问题",
        confidence=0.9,
        reason="物流延迟",
    )
    runnable = FakeStructuredRunnable(expected)
    model = FakeChatModel(runnable)
    monkeypatch.setattr(task2, "get_chat_model", lambda: model)

    result = task2.classify("我的订单物流一直没有更新")

    assert isinstance(result, ClassificationResult)
    assert result == expected
    assert model.schema is ClassificationResult
    assert model.method == "json_schema"
    assert runnable.messages == [
        ("system", task2.SYSTEM_PROMPTS["classify"]),
        ("human", "我的订单物流一直没有更新"),
    ]


def test_structured_output_parser_error_is_wrapped(monkeypatch):
    from langchain_core.exceptions import OutputParserException

    runnable = FakeStructuredRunnable(OutputParserException("invalid result"))
    monkeypatch.setattr(task2, "get_chat_model", lambda: FakeChatModel(runnable))

    with pytest.raises(task2.StructuredOutputError, match="未通过"):
        task2.classify("这是一条反馈")


def test_empty_input_is_rejected_before_model_call(monkeypatch):
    def fail_if_called():
        pytest.fail("empty input must not construct or invoke a model")

    monkeypatch.setattr(task2, "get_chat_model", fail_if_called)

    with pytest.raises(ValueError, match="不能为空"):
        task2.classify("   ")
