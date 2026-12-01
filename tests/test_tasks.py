
from types import SimpleNamespace

import pytest

from app import tasks
from app.tasks import (
    StructuredOutputError,
    classify,
    extract_keywords,
    summarize,
)


def make_response(content: str, finish_reason: str = "stop"):
    """构造模拟的大模型响应。"""
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason=finish_reason,
                message=SimpleNamespace(content=content),
            )
        ]
    )


def test_summarize(monkeypatch):
    """摘要任务应返回模型生成的文本。"""

    def fake_chat(**kwargs):
        return make_response("这是一段测试摘要。")

    monkeypatch.setattr(tasks, "chat_with_metrics", fake_chat)

    result = summarize("这是一段很长的测试文本。")

    assert result == "这是一段测试摘要。"


def test_classify_success(monkeypatch):
    """分类任务应将合法 JSON 转换成 Pydantic 对象。"""

    def fake_chat(**kwargs):
        return make_response(
            '{"category":"订单问题",'
            '"confidence":0.95,'
            '"reason":"物流速度慢"}'
        )

    monkeypatch.setattr(tasks, "chat_with_metrics", fake_chat)

    result = classify("我的快递一直没有送到。")

    assert result.category == "订单问题"
    assert result.confidence == 0.95
    assert result.reason == "物流速度慢"


def test_keywords_success(monkeypatch):
    """关键词任务应返回合法的关键词列表。"""

    def fake_chat(**kwargs):
        return make_response(
            '{"keywords":["人工智能","软件开发"]}'
        )

    monkeypatch.setattr(tasks, "chat_with_metrics", fake_chat)

    result = extract_keywords("人工智能正在改变软件开发行业。")

    assert result.keywords == ["人工智能", "软件开发"]


def test_classify_repair_once(monkeypatch):
    """第一次输出不合法时，应修复一次并成功返回。"""

    responses = iter([
        make_response('{"category":"未知类别"}'),
        make_response(
            '{"category":"订单问题",'
            '"confidence":0.9,'
            '"reason":"物流延迟"}'
        ),
    ])

    calls = []

    def fake_chat(**kwargs):
        calls.append(kwargs)
        return next(responses)

    monkeypatch.setattr(tasks, "chat_with_metrics", fake_chat)

    result = classify("快递一直没有送到。")

    assert result.category == "订单问题"
    assert len(calls) == 2

    # 第二次请求中应包含第一次模型的错误输出。
    repair_messages = calls[1]["messages"]
    assert repair_messages[-2]["role"] == "assistant"
    assert repair_messages[-2]["content"] == '{"category":"未知类别"}'


def test_classify_repair_failed(monkeypatch):
    """修复一次后仍然不合法，应抛出明确异常。"""

    responses = iter([
        make_response('{"category":"未知类别"}'),
        make_response('{"category":"还是未知类别"}'),
    ])

    def fake_chat(**kwargs):
        return next(responses)

    monkeypatch.setattr(tasks, "chat_with_metrics", fake_chat)

    with pytest.raises(StructuredOutputError):
        classify("快递一直没有送到。")


def test_empty_choices(monkeypatch):
    """模型返回空 choices 时，应明确报错。"""

    def fake_chat(**kwargs):
        return SimpleNamespace(choices=[])

    monkeypatch.setattr(tasks, "chat_with_metrics", fake_chat)

    with pytest.raises(RuntimeError, match="空 choices"):
        summarize("测试文本")


def test_incomplete_response(monkeypatch):
    """模型输出被截断时，不应继续解析。"""

    def fake_chat(**kwargs):
        return make_response(
            '{"category":"订单问题"',
            finish_reason="length",
        )

    monkeypatch.setattr(tasks, "chat_with_metrics", fake_chat)

    with pytest.raises(tasks.IncompleteResponseError):
        classify("快递一直没有送到。")
