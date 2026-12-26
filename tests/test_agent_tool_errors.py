"""Regression tests for tool failures and LangGraph tool-message pairing."""

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.prebuilt import ToolNode
from langgraph.runtime import Runtime

from app.agent import tools as agent_tools


def test_retrieval_failure_still_produces_matching_tool_message(monkeypatch):
    def fail_to_connect():
        raise RuntimeError("Milvus server unavailable")

    monkeypatch.setattr(
        agent_tools, "get_reranked_hierarchical_retriever", fail_to_connect
    )
    tool_call_id = "call_retrieval_failure"
    node = ToolNode([agent_tools.retrieve_information])

    result = node.invoke(
        {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": agent_tools.retrieve_information.name,
                            "args": {"query": "刷牙时牙龈出血"},
                            "id": tool_call_id,
                            "type": "tool_call",
                        }
                    ],
                )
            ]
        },
        runtime=Runtime(),
    )

    assert len(result["messages"]) == 1
    tool_message = result["messages"][0]
    assert isinstance(tool_message, ToolMessage)
    assert tool_message.tool_call_id == tool_call_id
    assert "retrieve_information 执行失败" in tool_message.content
    assert "Milvus server unavailable" in tool_message.content


def test_web_search_failure_is_returned_as_tool_output(monkeypatch):
    class BrokenSearch:
        def invoke(self, payload):
            raise RuntimeError("Tavily unavailable")

    monkeypatch.setattr(agent_tools, "_tavily_search", BrokenSearch())

    result = agent_tools.web_search.invoke({"query": "latest medical news"})

    assert "web_search 执行失败" in result
    assert "Tavily unavailable" in result
