
import json
from typing import Callable, Any


class ToolManager:
    """管理 LLM Function Calling 工具。"""

    def __init__(self):
        # 工具名称 -> Python 函数
        self.registry: dict[str, Callable] = {}

        # 提供给 LLM 的工具描述
        self.tools: list[dict] = []

    def register(
        self,
        name: str,
        description: str,
        parameters: dict,
        function: Callable,
    ):
        """注册一个工具。"""

        if name in self.registry:
            raise ValueError(f"工具 {name} 已经注册")

        # 保存实际执行函数
        self.registry[name] = function

        # 保存工具描述
        self.tools.append({
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": parameters,
            },
        })

    def get_tools(self) -> list[dict]:
        """获取所有工具描述，传给 LLM。"""
        return self.tools

    def execute(self, tool_call) -> str:
        """执行 LLM 返回的工具调用。"""

        function_name = tool_call.function.name
        arguments = json.loads(tool_call.function.arguments)

        function = self.registry.get(function_name)

        if function is None:
            raise ValueError(f"未知工具：{function_name}")

        result = function(**arguments)

        return str(result)

    def has_tool(self, name: str) -> bool:
        """判断工具是否已经注册。"""
        return name in self.registry

    def list_tools(self) -> list[str]:
        """获取所有已注册工具名称。"""
        return list(self.registry.keys())
