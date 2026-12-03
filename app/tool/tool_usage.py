from app.tool.tools import ToolManager
def use_tool(message, tool_manager: ToolManager) -> list:
    messages = []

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

    return messages