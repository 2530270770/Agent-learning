from types import SimpleNamespace

import pytest

import tempdir.prompt as prompt


def make_response(content, finish_reason="stop"):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content),
                finish_reason=finish_reason,
            )
        ]
    )


def test_classify_feedback_returns_content_and_requests_full_response(monkeypatch):
    expected = '{"category":"产品问题","confidence":0.9,"reason":"商品无法开机"}'
    calls = {}

    def fake_chat(messages, **kwargs):
        calls.update(kwargs)
        return make_response(expected)

    monkeypatch.setattr(prompt, "chat_with_metrics", fake_chat)

    result = prompt.classify_feedback("商品无法开机")

    assert result == expected
    assert calls["full_info"] is True


def test_classify_feedback_raises_when_finish_reason_is_length(monkeypatch):
    monkeypatch.setattr(
        prompt,
        "chat_with_metrics",
        lambda *args, **kwargs: make_response('{"category":"产品', "length"),
    )

    with pytest.raises(prompt.IncompleteResponseError, match="max_tokens"):
        prompt.classify_feedback("商品无法开机")


def test_evaluate_continues_after_invalid_json(monkeypatch, capsys):
    dataset = [
        {
            "id": 1,
            "feedback": "第一条反馈",
            "expected_category": "产品问题",
        },
        {
            "id": 2,
            "feedback": "第二条反馈",
            "expected_category": "订单问题",
        },
    ]
    responses = iter(
        [
            "not-json",
            '{"category":"订单问题","confidence":0.95,"reason":"物流未更新"}',
        ]
    )

    monkeypatch.setattr(prompt, "load_dataset", lambda _path: dataset)
    monkeypatch.setattr(prompt, "classify_feedback", lambda _feedback: next(responses))

    prompt.evaluate()
    output = capsys.readouterr().out

    assert "ID：1" in output
    assert "模型预测：解析失败" in output
    assert "ID：2" in output
    assert "模型预测：订单问题" in output
    assert "测试总数：2" in output
    assert "预测正确：1" in output
