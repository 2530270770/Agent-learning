from app.tool.tools import ToolManager
import app.logger  # noqa: F401  # 导入时初始化项目日志配置
import logging
logger = logging.getLogger(__name__)
def use_tool(message, tool_manager: ToolManager) -> list:

    messages = []

    for tool_call in message.tool_calls:

        tool_name = tool_call.function.name

        print(f"\n[调用工具：{tool_name}]")

        try:
            result = tool_manager.execute(tool_call)
            content = str(result)

        except Exception:
            logger.exception("工具执行失败：%s", tool_name)
            content = f"工具 {tool_name} 执行失败，请根据错误重新调整参数。"

        messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": content,
        })

    return messages