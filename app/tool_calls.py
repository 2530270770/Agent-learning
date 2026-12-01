from app.llm import chat_with_metrics as chat

tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "查询指定城市天气",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
            "additionalProperties": False,
        },
    },
}]

messages = [
    {
        "role": "user",
        "content": "今天深圳天气如何"
    }
]

print(chat(messages=messages,tools=tools))
