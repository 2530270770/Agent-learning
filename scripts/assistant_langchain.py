"""CLI entry point for the persistent LangChain Agent."""

import argparse
import json
import os
import uuid
from pathlib import Path

CHECKPOINT_DB_PATH = Path("data/checkpoints/agent.sqlite3")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LangChain RAG Agent")
    parser.add_argument("--thread-id", help="复用 thread_id 从 SQLite Checkpointer 恢复会话")
    return parser


def _message_text(message) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block if isinstance(block, str) else block.get("text", "")
            for block in content
            if isinstance(block, str) or (isinstance(block, dict) and block.get("type") == "text")
        )
    return ""


def stream_agent_events(agent, messages, config):
    """Yield model chunks and LangGraph node updates from one Agent turn."""
    for mode, chunk in agent.stream(
        {"messages": messages},
        config=config,
        stream_mode=["messages", "updates"],
    ):
        if mode == "messages":
            message, metadata = chunk
            yield "message", message, metadata
        elif mode == "updates":
            yield "update", chunk, {}


def _print_agent_update(update) -> None:
    for node_name, state_update in update.items():
        messages = state_update.get("messages", []) if isinstance(state_update, dict) else []
        for message in messages:
            for call in getattr(message, "tool_calls", None) or []:
                print(f"\n[Tool Call] {call.get('name', 'unknown')}")
                print(f"[Tool Args] {json.dumps(call.get('args', {}), ensure_ascii=False)}")
                print(f"[Tool Use] 正在执行 {call.get('name', 'tool')} ...", flush=True)
            if node_name == "tools" and getattr(message, "type", "") == "tool":
                name = getattr(message, "name", "tool")
                result = _message_text(message)
                preview = result if len(result) <= 800 else result[:800] + "...（结果已截断）"
                print(f"\n[Tool Result] {name}\n{preview}\n[Tool Result] 执行完成\n", flush=True)


def _is_incomplete_tool_history_error(exc: Exception) -> bool:
    """Identify checkpoints containing an assistant tool call without its ToolMessage."""
    message = str(exc).lower()
    return "tool_call_id" in message and (
        "tool_calls" in message or "tool message" in message
    )


def run_agent(thread_id: str | None = None) -> None:
    os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")
    from langgraph.checkpoint.sqlite import SqliteSaver

    from app.agent.factory import create_assistant_agent

    thread_id = thread_id or str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    CHECKPOINT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        with SqliteSaver.from_conn_string(str(CHECKPOINT_DB_PATH)) as checkpointer:
            checkpointer.setup()
            agent = create_assistant_agent(streaming=True, checkpointer=checkpointer)
            print("LangChain RAG Agent 已启动，输入 exit/quit 退出。")
            print(f"当前 thread_id：{thread_id}")
            print(f"状态数据库：{CHECKPOINT_DB_PATH}")
            print("再次启动时使用 --thread-id <上面的 ID> 可恢复该会话。")
            while True:
                try:
                    question = input("你：").strip()
                except (EOFError, KeyboardInterrupt):
                    print("\n对话结束。")
                    return
                if question.lower() in {"exit", "quit"}:
                    return
                if not question:
                    continue
                print("助手：", end="", flush=True)
                try:
                    for event_type, payload, metadata in stream_agent_events(
                        agent, [{"role": "user", "content": question}], config
                    ):
                        if event_type == "update":
                            _print_agent_update(payload)
                        elif metadata.get("langgraph_node") == "model":
                            chunk_text = _message_text(payload)
                            if chunk_text:
                                print(chunk_text, end="", flush=True)
                    print("\n")
                except Exception as exc:
                    print(f"\nAgent 流式请求失败：{exc}")
                    if _is_incomplete_tool_history_error(exc):
                        # This thread already contains an unresolved assistant tool call.
                        # Reusing it will keep sending invalid history to the model.
                        thread_id = str(uuid.uuid4())
                        config = {"configurable": {"thread_id": thread_id}}
                        print(
                            "检测到历史会话存在未闭合的工具调用，已自动切换到新会话。"
                            f"新 thread_id：{thread_id}",
                            flush=True,
                        )
    finally:
        from app.rag.factory import close_hierarchical_hybrid_retriever

        close_hierarchical_hybrid_retriever()


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_agent(args.thread_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
