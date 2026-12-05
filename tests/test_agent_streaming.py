"""Offline tests for streaming LangChain agent output."""
from types import SimpleNamespace

from scripts.assistant_langchain import stream_agent_response


class FakeAgent:
    def stream(self, payload, stream_mode):
        assert payload["messages"][-1]["content"] == "hello"
        assert stream_mode == "messages"
        yield SimpleNamespace(content="Hi"), {"langgraph_node": "model"}
        yield SimpleNamespace(content="tool result"), {"langgraph_node": "tools"}
        yield SimpleNamespace(content=[{"type": "text", "text": " there"}]), {
            "langgraph_node": "model"
        }


def test_stream_agent_response_yields_only_model_text():
    chunks = list(
        stream_agent_response(
            FakeAgent(),
            [{"role": "user", "content": "hello"}],
        )
    )
    assert chunks == ["Hi", " there"]
