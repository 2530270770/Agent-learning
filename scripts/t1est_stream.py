
import time

from app.llm import stream_chat_with_metrics


messages = [
    {
        "role": "system",
        "content": "你是一个乐于助人的 Python 助教。",
    },
    {
        "role": "user",
        "content": "请用 5 句话解释什么是 Python 生成器。",
    },
]

print("开始请求模型...\n")

start = time.perf_counter()

for chunk in stream_chat_with_metrics(
    messages,
    temperature=0.2,
    max_tokens=512,
):
    print(chunk, end="", flush=True)

elapsed = time.perf_counter() - start

print("\n\n流式请求结束")
print(f"总耗时: {elapsed:.2f}s")
