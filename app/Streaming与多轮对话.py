import os
from openai import OpenAI
from app.config import settings

client = OpenAI(
    api_key=settings.openai_api_key,
    base_url="https://api.llm.ustc.edu.cn/v1"
)

messages = [
    {"role": "system", "content": "你是一个乐于助人的ai助手,你的每次回复都不超过三句话"},
]

def chat_streaming(user_input: str):
    messages.append({"role": "user", "content": user_input})

    stream = client.chat.completions.create(
        model="deepseek-flash",
        messages=messages,
        stream=True
    )
    response = ""
    print("AI: ", end="")
    for chunk in stream:
        if not chunk.choices:
            continue

        delta = chunk.choices[0].delta

        if delta.content:
            response += delta.content
            print(delta.content, end="", flush=True)
    messages.append({"role": "assistant", "content": response})
    print()

if __name__ == '__main__':
    
    while True:
        user_input = str(input("user: "))
        quit = ["quit","exit","/q","q","退出"]
        if user_input in quit:
            print("AI: 拜拜!")
            break;
        chat_streaming(user_input=user_input)
