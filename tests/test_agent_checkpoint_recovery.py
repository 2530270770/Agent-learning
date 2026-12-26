"""Tests for recovery from stale checkpoints with unresolved tool calls."""

from scripts.assistant_langchain import _is_incomplete_tool_history_error


def test_detects_provider_error_for_unanswered_tool_call():
    error = RuntimeError(
        "messages.[2].role: an assistant message with 'tool_calls' must be "
        "followed by tool messages responding to each 'tool_call_id'"
    )
    assert _is_incomplete_tool_history_error(error)


def test_does_not_reset_thread_for_unrelated_errors():
    assert not _is_incomplete_tool_history_error(
        RuntimeError("Milvus server unavailable")
    )
    assert not _is_incomplete_tool_history_error(
        RuntimeError("model rate limit exceeded")
    )
