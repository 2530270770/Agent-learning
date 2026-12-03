from app.llm import stream_chat
from app.llm import chat_with_metrics as chat
from app.tool.tools import ToolManager
from app.knowledge.retriever import Retriever
import json
from app.tasks import summarize
from app.tool.tools_list import tool_manager
from app.tool.tool_usage import use_tool

MAX_TOOL_ITERATIONS = 5
CHAT_SYSTEM_PROMPT = """
你是一个智能助手,可以适当调用工具来回答用户的问题。
请准确、清晰地回答用户的问题。
如果不确定答案，请明确说明，不允许编造信息。
"""


def run_chat() -> None:
    """运行支持上下文和 Function Calling 的对话。"""

    messages = [
        {
            "role": "system",
            "content": CHAT_SYSTEM_PROMPT,
        }
    ]



    print("智能文本处理助手已启动。")
    print("输入 exit 或 quit 退出对话。\n")

    while True:

        # 1. 对历史消息进行摘要压缩
        if len(messages) > 10:
            history = json.dumps(
                messages[1:],
                ensure_ascii=False,
                default=str,
            )

            try:
                sum_content = summarize(history)

                messages = [
                    {
                        "role": "system",
                        "content": CHAT_SYSTEM_PROMPT,
                    },
                    {
                        "role": "user",
                        "content": (
                            "以下是之前对话的摘要，"
                            "请结合这些信息继续回答：\n"
                            f"{sum_content}"
                        ),
                    },
                ]

            except Exception as e:
                print(f"历史摘要失败：{e}")

        # 2. 获取用户输入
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

        # 获取用户输入后
        history_length = len(messages)

        messages.append({
            "role": "user",
            "content": user_input,
        })

        try:
            while True:
                for iteration in range(MAX_TOOL_ITERATIONS):
                    response = chat(
                        messages=messages,
                        tools=tool_manager.get_tools(),
                        full_info=True,
                    )

                    message = response.choices[0].message

                    if not message.tool_calls:
                        print(f"助手：{message.content}\n")

                        messages.append({
                            "role": "assistant",
                            "content": message.content,
                        })

                        break

                    messages.append(
                        message.model_dump(exclude_none=True)
                    )

                    messages.extend(use_tool(message, tool_manager))

                else:
                    print("工具调用次数超过限制，请重新提问。")
        except Exception as e:
            del messages[history_length:]
            print(f"\n请求失败：{e}")
            continue

        print("#"*10+"历史消息"+"#"*10)
        for item in messages:
            print(item)
        print("#"*24)




if __name__ == "__main__":
    # print(run_tool_calling("你好"))
    # print(
    #     json.dumps(
    #         tool_manager.get_tools(),
    #         ensure_ascii=False,
    #         indent=2,
    #     )
    # )
    run_chat()