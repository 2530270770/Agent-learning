from openai import OpenAI

from app.config import settings

client = OpenAI(
    api_key=settings.openai_api_key,
    base_url=settings.openai_base_url,
    timeout=60.0,
    max_retries=0,  # 重试由我们自己控制，避免乘法重试
)


def chat(messages: list[dict], temperature: float = 0.2) -> str:
    resp = client.chat.completions.create(
        model=settings.llm_model,
        messages=messages,
        temperature=temperature,
    )
    return resp.choices[0].message.content or ""