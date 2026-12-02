
import json
from typing import Callable, Any
import inspect
from typing import get_type_hints

class ToolManager:
    """管理 LLM Function Calling 工具。"""

    def __init__(self):
        # 工具名称 -> Python 函数
        self.registry: dict[str, Callable] = {}

        # 提供给 LLM 的工具描述
        self.tools: list[dict] = []

    def _build_parameters(self, function: Callable) -> dict:
        """根据 Python 函数签名自动生成 JSON Schema。"""

        signature = inspect.signature(function)
        type_hints = get_type_hints(function)

        # Python 类型 -> JSON Schema 类型
        type_mapping = {
            str: "string",
            int: "integer",
            float: "number",
            bool: "boolean",
            list: "array"
        }

        properties = {}
        required = []

        for name, param in signature.parameters.items():

            # 获取参数类型
            python_type = type_hints.get(name)

            if python_type not in type_mapping:
                raise TypeError(
                    f"工具参数 {name} 使用了不支持的类型：{python_type}"
                )

            properties[name] = {
                "type": type_mapping[python_type],
            }

            # 没有默认值的参数为必填参数
            if param.default is inspect.Parameter.empty:
                required.append(name)

        return {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        }


    def register(
        self,
        name: str,
        description: str,
        parameters: dict,
        function: Callable,
    ):
        """手动注册一个工具。"""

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

    def tool(self, function: Callable):
        """通过装饰器注册工具。"""

        name = function.__name__
        description = inspect.getdoc(function) or ""

        if name in self.registry:
            raise ValueError(f"工具 {name} 已经注册")

        parameters = self._build_parameters(function)

        # 保存实际执行函数
        self.registry[name] = function

        # 保存提供给 LLM 的工具描述
        self.tools.append({
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": parameters,
            },
        })

        return function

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
