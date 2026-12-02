from app.llm import stream_chat
from app.llm import chat_with_metrics as chat
from app.tools import ToolManager
from app.knowledge.retriever import Retriever
import json
from app.tasks import summarize

CHAT_SYSTEM_PROMPT = """
你是一个智能助手,可以适当调用工具来回答用户的问题。
请准确、清晰地回答用户的问题。
如果不确定答案，请明确说明，不允许编造信息。
"""


# 创建工具管理器
tool_manager = ToolManager()
retriever = Retriever()

# 定义实际工具函数
@tool_manager.tool
def get_weather(city: str) -> str:
    """查询指定城市天气"""
    weather_data = {
        "深圳": "晴天，气温55℃，湿度60%",
        "北京": "多云，气温12℃，湿度35%",
        "上海": "小雨，气温18℃，湿度75%",
    }

    return weather_data.get(city, "暂无天气数据")

@tool_manager.tool
def retrieve_information(query: str) -> str:
    """在知识库中搜索相关知识"""
    results = retriever.retrieve(
        query=query,
        top_k=3,
        min_score=0.0,
    )

    return str(results)


# 注册工具
# tool_manager.register(
#     name="get_weather",
#     description="查询指定城市天气",
#     parameters={
#         "type": "object",
#         "properties": {
#             "city": {
#                 "type": "string",
#                 "description": "城市名称",
#             }
#         },
#         "required": ["city"],
#         "additionalProperties": False,
#     },
#     function=get_weather,
# )

# tool_manager.register(
#     name="retrieve_information",
#     description="在知识库中搜索相关知识",
#     parameters={
#         "type": "object",
#         "properties": {
#             "query": {
#                 "type": "string",
#                 "description": "用户的问题"
#             }
#         },
#         "required": ["query"],
#         "additionalProperties": False,
#     },
#     function=retrieve_information,
# )

def tool_result(messages: list, tool_calls: list) -> str:
    for tool_call in tool_calls:
        try:
            result = tool_manager.execute(tool_call)
        except Exception as e:
            result = f"工具执行失败：{e}"

        messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": result,
        })
    return messages



def run_tool_calling(user_input: str) -> str:

    messages = [
        {"role": "user", "content": user_input}
    ]

    while True:

        response = chat(
            messages=messages,
            tools=tool_manager.get_tools(),
            full_info=True
        )

        message = response.choices[0].message

        messages.append(message)

        # 没有工具调用，直接返回最终回答
        if not message.tool_calls:
            return message.content

        # 执行工具调用
        for tool_call in message.tool_calls:

            try:
                result = tool_manager.execute(tool_call)
            except Exception as e:
                result = f"工具执行失败：{e}"

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result,
            })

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

        # 3. 将用户消息加入上下文
        messages.append({
            "role": "user",
            "content": user_input,
        })

        # 4. 开始当前轮次的 LLM / Tool 循环
        try:
            while True:

                response = chat(
                    messages=messages,
                    tools=tool_manager.get_tools(),
                    full_info=True,
                )

                message = response.choices[0].message

                if not message.tool_calls:
                    print(f"助手：{message.content}\n")
                    messages.append(
                        {"role": "assistant","content": message.content}
                    )
                    break


                # 保存 assistant 消息，包括可能存在的 tool_calls
                messages.append(
                    message.model_dump(exclude_none=True)
                )

                # 6. 执行工具调用
                for tool_call in message.tool_calls:

                    tool_name = tool_call.function.name

                    print(f"\n[调用工具：{tool_name}]")

                    try:
                        result = tool_manager.execute(tool_call)

                    except Exception as e:
                        result = f"工具执行失败：{e}"

                    # 7. 将工具执行结果追加到上下文
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": str(result),
                    })

                # 继续 while 循环：
                # 将工具执行结果交给 LLM，让它生成最终回答

        except Exception as e:
            # 删除本轮未完成的用户消息及后续消息
            # 防止不完整的 tool_calls 留在历史中
            messages.pop()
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