from types import SimpleNamespace

import httpx
import pytest
from openai import APIConnectionError

import app.llm as llm


def make_response(content="ok", finish_reason="stop"):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content),
                finish_reason=finish_reason,
            )
        ],
        usage=None,
    )


def test_chat_with_metrics_returns_content(monkeypatch):
    response = make_response("hello")
    monkeypatch.setattr(llm, "_create_completion", lambda *args, **kwargs: response)

    result = llm.chat_with_metrics([{"role": "user", "content": "hi"}])

    assert result == "hello"


def test_chat_with_metrics_can_return_full_response(monkeypatch):
    response = make_response("hello")
    monkeypatch.setattr(llm, "_create_completion", lambda *args, **kwargs: response)

    result = llm.chat_with_metrics(
        [{"role": "user", "content": "hi"}],
        full_info=True,
    )

    assert result is response


def test_chat_with_metrics_retries_connection_error(monkeypatch):
    response = make_response("recovered")
    calls = 0
    sleeps = []

    def fake_create_completion(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise APIConnectionError(
                request=httpx.Request("POST", "https://example.com")
            )
        return response

    monkeypatch.setattr(llm, "_create_completion", fake_create_completion)
    monkeypatch.setattr(llm.time, "sleep", sleeps.append)

    result = llm.chat_with_metrics(
        [{"role": "user", "content": "hi"}],
        max_attempts=2,
    )

    assert result == "recovered"
    assert calls == 2
    assert sleeps == [1.2]


def test_chat_with_metrics_does_not_retry_non_retryable_error(monkeypatch):
    calls = 0

    def fake_create_completion(*args, **kwargs):
        nonlocal calls
        calls += 1
        raise ValueError("bad request")

    monkeypatch.setattr(llm, "_create_completion", fake_create_completion)

    with pytest.raises(ValueError, match="bad request"):
        llm.chat_with_metrics(
            [{"role": "user", "content": "hi"}],
            max_attempts=3,
        )

    assert calls == 1


def test_chat_with_metrics_validates_max_attempts():
    with pytest.raises(ValueError, match="max_attempts"):
        llm.chat_with_metrics(
            [{"role": "user", "content": "hi"}],
            max_attempts=0,
        )
