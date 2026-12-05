"""Offline tests for LangGraph agent streaming and observability."""
from types import SimpleNamespace

from scripts.assistant_langchain import (
    _print_agent_update,
    stream_agent_events,
)


class FakeAgent:
    def stream(self, payload, config, stream_mode):
        assert payload["messages"][-1]["content"] == "hello"
        assert config == {"configurable": {"thread_id": "test-thread"}}
        assert stream_mode == ["messages", "updates"]
        yield "messages", (
            SimpleNamespace(content="Hi"),
            {"langgraph_node": "model"},
        )
        yield "updates", {
            "model": {
                "messages": [
                    SimpleNamespace(
                        content="",
                        tool_calls=[
                            {
                                "name": "retrieve_information",
                                "args": {"query": "FAISS"},
                                "id": "call_001",
                            }
                        ],
                    )
                ]
            }
        }
        yield "updates", {
            "tools": {
                "messages": [
                    SimpleNamespace(
                        type="tool",
                        name="retrieve_information",
                        content="FAISS is a vector search library.",
                    )
                ]
            }
        }
        yield "messages", (
            SimpleNamespace(content=[{"type": "text", "text": " there"}]),
            {"langgraph_node": "model"},
        )


def test_stream_agent_events_yields_model_chunks_and_node_updates():
    events = list(
        stream_agent_events(
            FakeAgent(),
            [{"role": "user", "content": "hello"}],
            {"configurable": {"thread_id": "test-thread"}},
        )
    )
    assert [event[0] for event in events] == [
        "message",
        "update",
        "update",
        "message",
    ]
    assert events[0][1].content == "Hi"
    assert "model" in events[1][1]
    assert "tools" in events[2][1]
    assert events[3][1].content[0]["text"] == " there"


def test_print_agent_update_displays_tool_call_and_result(capsys):
    _print_agent_update(
        {
            "model": {
                "messages": [
                    SimpleNamespace(
                        tool_calls=[
                            {
                                "name": "retrieve_information",
                                "args": {"query": "FAISS"},
                            }
                        ]
                    )
                ]
            },
            "tools": {
                "messages": [
                    SimpleNamespace(
                        type="tool",
                        name="retrieve_information",
                        content="FAISS is a vector search library.",
                    )
                ]
            },
        }
    )
    output = capsys.readouterr().out
    assert "[Tool Call] retrieve_information" in output
    assert '"query": "FAISS"' in output
    assert "[Tool Use] 正在执行 retrieve_information" in output
    assert "[Tool Result] retrieve_information" in output
    assert "FAISS is a vector search library." in output

def test_create_agent_receives_checkpointer(monkeypatch):
    import app.langchain_version.tools as agent_tools

    checkpointer = object()
    captured = {}

    monkeypatch.setattr(
        agent_tools,
        "get_chat_model",
        lambda streaming=False: "fake-model",
    )

    def fake_create_agent(**kwargs):
        captured.update(kwargs)
        return "fake-agent"

    monkeypatch.setattr(agent_tools, "create_agent", fake_create_agent)

    result = agent_tools.create_assistant_agent(
        streaming=True,
        checkpointer=checkpointer,
    )

    assert result == "fake-agent"
    assert captured["model"] == "fake-model"
    assert captured["checkpointer"] is checkpointer
