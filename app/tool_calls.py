
from app.llm import chat_with_metrics as chat
from app.tools import ToolManager


# 创建工具管理器
tool_manager = ToolManager()


# 定义实际工具函数
def get_weather(city: str) -> str:
    weather_data = {
        "深圳": "晴天，气温55℃，湿度60%",
        "北京": "多云，气温12℃，湿度35%",
        "上海": "小雨，气温18℃，湿度75%",
    }

    return weather_data.get(city, "暂无天气数据")


# 注册工具
tool_manager.register(
    name="get_weather",
    description="查询指定城市天气",
    parameters={
        "type": "object",
        "properties": {
            "city": {
                "type": "string",
                "description": "城市名称",
            }
        },
        "required": ["city"],
        "additionalProperties": False,
    },
    function=get_weather,
)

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


if __name__ == "__main__":
    print(run_tool_calling("今天深圳天气如何？"))
