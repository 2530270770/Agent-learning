from app.llm import stream_chat
from app.llm import chat_with_metrics as chat
from app.tool.tools import ToolManager
from app.knowledge.retriever import Retriever
import json
from app.tasks import summarize
from app.tool.tools_list import tool_manager
from app.tool.tool_usage import use_tool
from types import SimpleNamespace
from app.llm import stream_chat_with_tools


MAX_TOOL_ITERATIONS = 5
CHAT_SYSTEM_PROMPT = """
你是一个智能助手,可以适当调用工具来回答用户的问题。
请准确、清晰地回答用户的问题。
如果不确定答案，请明确说明，不允许编造信息。
"""

def comprise(messages: list) -> list:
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
            return messages
        except Exception as e:
            print(f"历史摘要失败：{e}")
            return messages
    else: 
        return messages


def stream_chat_with_tool_call(
    messages: list[dict],
    tool_manager,
) -> tuple[str, list[dict]]:
    """流式输出文本，并收集完整的工具调用信息。"""

    content_parts = []
    tool_calls = {}

    for chunk in stream_chat_with_tools(
        messages=messages,
        tools=tool_manager.get_tools(),
    ):
        if not chunk.choices:
            continue

        delta = chunk.choices[0].delta

        # 1. 处理普通文本
        if delta.content:
            print(delta.content, end="", flush=True)
            content_parts.append(delta.content)

        # 2. 收集工具调用片段
        if delta.tool_calls:
            for tool_delta in delta.tool_calls:
                index = tool_delta.index

                if index not in tool_calls:
                    tool_calls[index] = {
                        "id": "",
                        "type": "function",
                        "function": {
                            "name": "",
                            "arguments": "",
                        },
                    }

                current = tool_calls[index]

                # id 通常只在第一个 chunk 出现
                if tool_delta.id:
                    current["id"] = tool_delta.id

                # 工具名称可能分片到达
                if tool_delta.function and tool_delta.function.name:
                    current["function"]["name"] += (
                        tool_delta.function.name
                    )

                # arguments 一定要拼接，不能覆盖
                if tool_delta.function and tool_delta.function.arguments:
                    current["function"]["arguments"] += (
                        tool_delta.function.arguments
                    )

    print()

    # 按 index 排序，恢复工具调用顺序
    complete_tool_calls = [
        tool_calls[index]
        for index in sorted(tool_calls)
    ]

    return "".join(content_parts), complete_tool_calls
    

def run_stream_chat() -> None:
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
        messages = comprise(messages)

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
            # 最多允许 MAX_TOOL_ITERATIONS 轮工具调用。
            # 额外留一轮，让模型在工具执行完成后生成最终回答。
            for iteration in range(MAX_TOOL_ITERATIONS + 1):

                print("助手：", end="", flush=True)

                content, tool_calls = stream_chat_with_tool_call(
                    messages=messages,
                    tool_manager=tool_manager,
                )

                # 1. 没有工具调用，说明模型已经生成最终回答
                if not tool_calls:
                    messages.append({
                        "role": "assistant",
                        "content": content,
                    })
                    break

                # 2. 已经达到工具调用轮数上限
                if iteration == MAX_TOOL_ITERATIONS:
                    raise RuntimeError("工具调用轮数超过限制")

                # 3. 保存 assistant 发起工具调用的消息
                assistant_message = {
                    "role": "assistant",
                    "content": content or None,
                    "tool_calls": tool_calls,
                }

                messages.append(assistant_message)

                # 4. 把字典转换为 use_tool 当前需要的对象结构
                tool_call_objects = [
                    SimpleNamespace(
                        id=call["id"],
                        function=SimpleNamespace(
                            name=call["function"]["name"],
                            arguments=call["function"]["arguments"],
                        ),
                    )
                    for call in tool_calls
                ]

                message_object = SimpleNamespace(
                    tool_calls=tool_call_objects,
                )

                # 5. 执行工具，并保存工具结果
                tool_messages = use_tool(
                    message_object,
                    tool_manager,
                )

                messages.extend(tool_messages)

            else:
                raise RuntimeError("模型未能生成最终回答")

        except Exception as e:
            # 回滚本轮所有消息，避免留下不完整的工具调用记录
            del messages[history_length:]

            print(f"\n请求失败：{e}")
            continue

        print("#"*10+"历史消息"+"#"*10)
        for item in messages:
            print(item)
        print("#"*24) 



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
        messages = comprise(messages)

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
            for iteration in range(MAX_TOOL_ITERATIONS):
                response = chat(
                    messages=messages,
                    tools=tool_manager.get_tools(),
                    full_info=True,
                )

                message = response.choices[0].message
                if message.content:
                    print(f"助手：{message.content}\n")

                if not message.tool_calls:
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
    run_stream_chat()