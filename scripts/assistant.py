
"""智能文本处理助手命令行入口。"""

import argparse
import json
import sys
from pathlib import Path
from app.tool.tools import ToolManager
from app.llm import stream_chat
from app.tasks import (
    classify,
    extract_keywords,
    extract_news,
    summarize,
)

tool_manager = ToolManager()

CHAT_SYSTEM_PROMPT = """
你是一个智能文本处理助手。
请准确、清晰地回答用户的问题。
如果不确定答案，请明确说明，不要编造信息。
"""


def build_parser() -> argparse.ArgumentParser:
    """创建命令行参数解析器。"""

    parser = argparse.ArgumentParser(
        description="智能文本处理助手：支持摘要、分类、关键词提取、信息抽取和流式对话。"
    )

    parser.add_argument(
        "--task",
        choices=["summary", "classify", "keywords", "extract"],
        default="summary",
        help="选择任务，默认为 summary",
    )

    input_group = parser.add_mutually_exclusive_group()

    input_group.add_argument(
        "--text",
        type=str,
        help="直接输入待处理文本",
    )

    input_group.add_argument(
        "--file",
        type=Path,
        help="从文本文件读取输入",
    )

    parser.add_argument(
        "--chat",
        action="store_true",
        help="进入流式对话模式",
    )

    return parser


def read_input(args: argparse.Namespace, parser: argparse.ArgumentParser) -> str:
    """根据命令行参数读取文本。"""

    if args.text is not None:
        text = args.text

    elif args.file is not None:
        if not args.file.is_file():
            parser.error(f"输入文件不存在：{args.file}")

        try:
            text = args.file.read_text(encoding="utf-8")
        except OSError as exc:
            parser.error(f"读取文件失败：{exc}")

    else:
        # 支持通过管道传入文本，例如 type sample.txt | ...
        if sys.stdin.isatty():
            parser.error("请使用 --text、--file，或通过标准输入传入文本")

        text = sys.stdin.read()

    if not text.strip():
        parser.error("输入文本不能为空")

    return text


def print_result(result) -> None:
    """统一打印任务结果。"""

    if hasattr(result, "model_dump"):
        print(
            json.dumps(
                result.model_dump(),
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(result)


def run_task(task: str, text: str) -> None:
    """根据任务类型调用对应的任务函数。"""

    task_functions = {
        "summary": summarize,
        "classify": classify,
        "keywords": extract_keywords,
        "extract": extract_news,
    }

    function = task_functions[task]
    result = function(text)

    print_result(result)


def run_chat() -> None:
    """运行支持上下文的流式对话。"""

    messages = [
        {
            "role": "system",
            "content": CHAT_SYSTEM_PROMPT,
        }
    ]

    print("智能文本处理助手已启动。")
    print("输入 exit 或 quit 退出对话。\n")

    while True:
        if len(messages) > 10:
            sum_content = summarize(str(messages))
            messages = [
                {
                    "role": "system",
                    "content": CHAT_SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": f"以下是之前对话的摘要，请结合这些信息继续回答：\n{sum_content}"
                }
            ]
        try:
            user_input = input("你：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n对话结束。")
            break

        if user_input.lower() in {"exit", "quit"}:
            print("对话结束。")
            break

        if not user_input:
            continue

        messages.append(
            {
                "role": "user",
                "content": user_input,
            }
        )

        print("助手：", end="", flush=True)

        answer_parts = []

        try:
            for chunk in stream_chat(messages):
                print(chunk, end="", flush=True)
                answer_parts.append(chunk)

            print("\n")

        except Exception:
            # 请求失败时，移除尚未得到完整回答的用户消息。
            messages.pop()
            print("\n流式请求失败，请检查网络或 API 配置。")
            continue

        answer = "".join(answer_parts)

        messages.append(
            {
                "role": "assistant",
                "content": answer,
            }
        )
        # print("="*10 + "历史对话" + "="*10)
        # for item in messages:
        #     print(item)
        # print("="*10 + "历史对话" + "="*10)


def main(argv: list[str] | None = None) -> int:
    """命令行程序主入口。"""

    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.chat:
            if args.text is not None or args.file is not None:
                parser.error("--chat 不能与 --text 或 --file 同时使用")

            run_chat()
            return 0

        text = read_input(args, parser)
        run_task(args.task, text)

        return 0

    except KeyboardInterrupt:
        print("\n任务已取消。", file=sys.stderr)
        return 130

    except Exception as exc:
        print(f"任务执行失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
