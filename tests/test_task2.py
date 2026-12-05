"""Offline tests for response_format structured-output tasks."""
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.langchain_version import task2
from app.schemas import ClassificationResult


def _response(content: str):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


def test_response_format_is_json_object_and_result_is_validated(monkeypatch):
    captured = {}

    class Completions:
        @staticmethod
        def create(**kwargs):
            captured.update(kwargs)
            return _response(
                '{"category":"订单问题","confidence":0.9,"reason":"物流延迟"}'
            )

    monkeypatch.setattr(
        task2, "client",
        SimpleNamespace(chat=SimpleNamespace(completions=Completions())),
    )

    result = task2.classify("我的订单物流一直没有更新")

    assert isinstance(result, ClassificationResult)
    assert result.category == "订单问题"
    assert captured["response_format"] == {"type": "json_object"}
    assert "JSON Schema" in captured["messages"][0]["content"]


def test_invalid_json_schema_fields_raise_structured_output_error(monkeypatch):
    class Completions:
        @staticmethod
        def create(**kwargs):
            return _response(
                '{"category":"未知类别","confidence":1.5,"reason":"不合法"}'
            )

    monkeypatch.setattr(
        task2, "client",
        SimpleNamespace(chat=SimpleNamespace(completions=Completions())),
    )

    with pytest.raises(task2.StructuredOutputError, match="Pydantic 校验"):
        task2.classify("这是一条反馈")


def test_empty_input_is_rejected_before_api_call(monkeypatch):
    def fail_if_called(**kwargs):
        pytest.fail("empty input must not call the model")

    monkeypatch.setattr(
        task2, "client",
        SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fail_if_called))),
    )

    with pytest.raises(ValueError, match="不能为空"):
        task2.classify("   ")
