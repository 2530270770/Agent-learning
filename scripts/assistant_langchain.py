"""CLI for the LangChain implementation. Run from the repository root."""
import argparse
import json
import sys
from pathlib import Path

from app.langchain_version.tasks import classify, extract_keywords, extract_news, stream_chat, summarize

CHAT_SYSTEM_PROMPT = """你是一个智能文本处理助手。请准确、清晰地回答用户问题；不确定时明确说明，不要编造。"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LangChain 版智能文本处理助手")
    parser.add_argument("--task", choices=["summary", "classify", "keywords", "extract"], default="summary")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--text")
    group.add_argument("--file", type=Path)
    parser.add_argument("--chat", action="store_true", help="进入 LangChain 流式多轮对话")
    parser.add_argument("--agent", action="store_true", help="进入 LangChain Agent 工具调用模式")
    return parser


def read_text(args, parser) -> str:
    if args.text is not None:
        value = args.text
    elif args.file is not None:
        if not args.file.is_file():
            parser.error(f"输入文件不存在：{args.file}")
        value = args.file.read_text(encoding="utf-8")
    elif not sys.stdin.isatty():
        value = sys.stdin.read()
    else:
        parser.error("请使用 --text、--file 或标准输入")
    if not value.strip():
        parser.error("输入文本不能为空")
    return value


def run_chat() -> None:
    messages = [("system", CHAT_SYSTEM_PROMPT)]
    print("LangChain 流式对话已启动，输入 exit/quit 退出。")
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
        messages.append(("human", question))
        print("助手：", end="", flush=True)
        parts = []
        try:
            for chunk in stream_chat(messages):
                print(chunk, end="", flush=True)
                parts.append(chunk)
            print("\n")
            messages.append(("ai", "".join(parts)))
        except Exception as exc:
            messages.pop()
            print(f"\n流式请求失败：{exc}")


def _message_text(message) -> str:
    """Extract user-visible text from a LangChain message chunk."""
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "".join(parts)
    return ""


def stream_agent_events(agent, messages):
    """Yield both model message chunks and completed LangGraph node updates."""
    for mode, chunk in agent.stream(
        {"messages": messages},
        stream_mode=["messages", "updates"],
    ):
        if mode == "messages":
            message, metadata = chunk
            yield "message", message, metadata
        elif mode == "updates":
            yield "update", chunk, {}


def _print_agent_update(update) -> None:
    """Print tool-call requests and tool results from LangGraph node updates."""
    for node_name, state_update in update.items():
        node_messages = state_update.get("messages", []) if isinstance(state_update, dict) else []
        for message in node_messages:
            tool_calls = getattr(message, "tool_calls", None) or []
            for tool_call in tool_calls:
                name = tool_call.get("name", "unknown")
                args = tool_call.get("args", {})
                print(f"\n[Tool Call] {name}")
                print(f"[Tool Args] {json.dumps(args, ensure_ascii=False)}")
                print(f"[Tool Use] 正在执行 {name} ...", flush=True)

            if node_name == "tools" and getattr(message, "type", "") == "tool":
                tool_name = getattr(message, "name", "tool")
                result = _message_text(message)
                preview = result if len(result) <= 800 else result[:800] + "...（结果已截断）"
                print(f"\n[Tool Result] {tool_name}")
                print(preview or "（工具返回空结果）")
                print("[Tool Result] 执行完成\n", flush=True)


def run_agent() -> None:
    from app.langchain_version.tools import create_assistant_agent

    agent = create_assistant_agent(True)
    history = []
    print("LangChain Agent 流式模式已启动，输入 exit/quit 退出。")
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

        history.append({"role": "user", "content": question})
        print("助手：", end="", flush=True)
        answer_parts = []
        try:
            for event_type, payload, metadata in stream_agent_events(agent, history):
                if event_type == "update":
                    _print_agent_update(payload)
                    continue

                if metadata.get("langgraph_node") != "model":
                    continue
                text = _message_text(payload)
                if text:
                    print(text, end="", flush=True)
                    answer_parts.append(text)

            print("\n")
            answer = "".join(answer_parts)
            if answer:
                history.append({"role": "assistant", "content": answer})
        except Exception as exc:
            history.pop()
            print(f"\nAgent 流式请求失败：{exc}")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.chat or args.agent:
            if args.text is not None or args.file is not None:
                parser.error("--chat/--agent 不能与 --text 或 --file 同时使用")
            if args.chat and args.agent:
                parser.error("--chat 和 --agent 不能同时使用")
            run_agent() if args.agent else run_chat()
            return 0
        text = read_text(args, parser)
        functions = {"summary": summarize, "classify": classify, "keywords": extract_keywords, "extract": extract_news}
        result = functions[args.task](text)
        if hasattr(result, "model_dump"):
            print(json.dumps(result.model_dump(), ensure_ascii=False, indent=2))
        else:
            print(result)
        return 0
    except KeyboardInterrupt:
        print("\n任务已取消。", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"任务执行失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
