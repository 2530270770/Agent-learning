from openai import OpenAI
from app.config import settings
import logging

import app.logger

logger = logging.getLogger(__name__)
client = OpenAI(
    api_key=settings.openai_api_key,
    base_url=settings.openai_base_url,
    timeout=60.0,
    max_retries=0,  # 重试由我们自己控制，避免乘法重试
)

def chat(messages: list[dict], temperature: float = 0.2, max_tokens: int = 100, full_content = False) -> str:
    
    resp = client.chat.completions.create(
        model=settings.llm_model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens
    )
    if full_content:
        return resp
    else:
        return resp.choices[0].message.content or ""


import time

from openai import APIConnectionError, APIStatusError, APITimeoutError, RateLimitError


def is_retryable(exc: Exception) -> bool:
    if isinstance(exc, (APITimeoutError, APIConnectionError, RateLimitError)):
        return True
    return isinstance(exc, APIStatusError) and exc.status_code in {500, 502, 503, 504}


def chat_with_retry(messages, max_attempts=3, max_tokens = 100, full_content = False):
    last_error = None
    for attempt in range(max_attempts):
        try:
            return chat(messages, max_tokens= max_tokens, full_content= full_content)
        except Exception as exc:
            if not is_retryable(exc):
                raise
            last_error = exc
            if attempt == max_attempts - 1:
                break
            time.sleep(2 ** attempt)
    raise RuntimeError(f"模型调用失败，已重试 {max_attempts} 次") from last_error

def chat_with_metrics(messages, temperature: float = 0.2, max_attempts: int = 3, full_info: bool=False,tools: list | None = None) -> str:
    last_error = None
    for attempt in range(1, max_attempts + 1):
        start = time.perf_counter()
        try:
            resp = client.chat.completions.create(
                model=settings.llm_model,
                messages=messages,
                temperature=temperature,
                timeout=60.0,
                tools = tools,
            )
            elapsed_ms = int((time.perf_counter() - start) * 1000)
            usage = resp.usage
            logger.info(
                "llm_call ok model=%s, attempt=%s, elapsed_ms=%s, prompt_tokens=%s, completion_tokens=%s",
                settings.llm_model,
                attempt,
                elapsed_ms,
                usage.prompt_tokens if usage else None,
                usage.completion_tokens if usage else None,
            )
            if full_info:
                return resp
            elif tools is not None:
                return resp.choices[0].message.tool_calls
            else: 
                return resp.choices[0].message.content or ""
        except Exception as exc:
            elapsed_ms = int((time.perf_counter() - start) * 1000)
            if not is_retryable(exc):
                logger.warning("llm_call fail-fast type=%s elapsed_ms=%s", type(exc).__name__, elapsed_ms)
                raise
            last_error = exc
            logger.warning("llm_call retry type=%s attempt=%s elapsed_ms=%s", type(exc).__name__, attempt, elapsed_ms)
            if attempt == max_attempts:
                break
            time.sleep((2 ** (attempt - 1)) + 0.2)
    raise RuntimeError(f"模型调用失败，已重试 {max_attempts} 次") from last_error





if __name__ == '__main__':
    # print(
    #     client.chat.completions.create(
    #         model=settings.llm_model,
    #         messages= [
    #             {"role": "assistant", "content": "你是一个乐于助人的历史老师"},
    #             {"role": "user", "content": "三句话讲述一下美国的历史"}
    #         ],
    #         temperature=1,
    #         max_tokens= 2,
    #     )
    # )
    messages= [
                {"role": "assistant", "content": "你是一个乐于助人的历史老师"},
                {"role": "user", "content": "三句话讲述一下美国的历史"}
            ]
    print(chat_with_metrics(messages))