"""统一的大模型调用入口。

普通请求支持有限次数的网络错误重试；流式请求不自动重试，
避免已经输出部分内容后从头请求，造成重复文本。
"""
import logging
import time
from collections.abc import Iterator
from typing import Any

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    OpenAI,
    RateLimitError,
)

from app.config import settings
import app.logger  # noqa: F401  # 导入时初始化项目日志配置

logger = logging.getLogger(__name__)

client = OpenAI(
    api_key=settings.openai_api_key,
    base_url=settings.openai_base_url,
    timeout=60.0,
    # 关闭 SDK 内置重试，统一由本模块控制，避免重试次数叠加。
    max_retries=0,
)

RETRYABLE_STATUS_CODES = {500, 502, 503, 504}
DEFAULT_MAX_TOKENS = 1024


def is_retryable(exc: Exception) -> bool:
    """判断异常是否适合重试。"""
    if isinstance(exc, (APITimeoutError, APIConnectionError, RateLimitError)):
        return True
    return (
        isinstance(exc, APIStatusError)
        and exc.status_code in RETRYABLE_STATUS_CODES
    )


def _create_completion(
    messages: list[dict[str, Any]],
    *,
    temperature: float = 0.2,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    tools: list | None = None,
    stream: bool = False,
    include_usage: bool = False,
) -> Any:
    """封装唯一的 Chat Completions 请求入口。"""
    kwargs: dict[str, Any] = {
        "model": settings.llm_model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        # DeepSeek 扩展参数，通过 OpenAI SDK 的 extra_body 透传。
        "extra_body": {
            "thinking": {
                "type": "enabled" if settings.llm_thinking_enabled else "disabled"
            }
        },
    }
    if tools is not None:
        kwargs["tools"] = tools

    if stream:
        kwargs["stream"] = True
        if include_usage:
            kwargs["stream_options"] = {"include_usage": True}

    return client.chat.completions.create(**kwargs)


def _log_success(resp: Any, *, attempt: int, elapsed_ms: int) -> None:
    """记录一次成功请求的耗时和 Token 用量。"""
    usage = getattr(resp, "usage", None)
    choices = getattr(resp, "choices", None) or []
    finish_reason = getattr(choices[0], "finish_reason", None) if choices else None
    logger.info(
        "llm_call ok model=%s attempt=%s elapsed_ms=%s finish_reason=%s "
        "prompt_tokens=%s completion_tokens=%s",
        settings.llm_model,
        attempt,
        elapsed_ms,
        finish_reason,
        usage.prompt_tokens if usage else None,
        usage.completion_tokens if usage else None,
    )


def _validate_max_attempts(max_attempts: int) -> None:
    if max_attempts < 1:
        raise ValueError("max_attempts 必须大于或等于 1")


def chat(
    messages: list[dict[str, Any]],
    temperature: float = 0.2,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    full_content: bool = False,
) -> str | Any:
    """发起一次普通请求；full_content=True 时返回完整 SDK 响应对象。"""
    resp = _create_completion(
        messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    if full_content:
        return resp
    return resp.choices[0].message.content or ""


def chat_with_retry(
    messages: list[dict[str, Any]],
    max_attempts: int = 3,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    full_content: bool = False,
    temperature: float = 0.2,
    tools: list | None = None,
) -> Any:
    """普通请求重试包装；只重试可恢复的网络/API 服务端错误。"""
    _validate_max_attempts(max_attempts)
    last_error: Exception | None = None

    for attempt in range(1, max_attempts + 1):
        try:
            resp = _create_completion(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                tools=tools,
            )
            if full_content:
                return resp
            if tools is not None:
                return resp.choices[0].message.tool_calls
            return resp.choices[0].message.content or ""
        except Exception as exc:
            if not is_retryable(exc):
                raise
            last_error = exc
            logger.warning(
                "llm_call retry type=%s attempt=%s/%s",
                type(exc).__name__,
                attempt,
                max_attempts,
            )
            if attempt < max_attempts:
                time.sleep(2 ** (attempt - 1))

    raise RuntimeError(
        f"模型调用失败，已尝试 {max_attempts} 次"
    ) from last_error


def chat_with_metrics(
    messages: list[dict[str, Any]],
    temperature: float = 0.2,
    max_attempts: int = 3,
    full_info: bool = False,
    tools: list | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> Any:
    """带重试和调用指标的普通请求。"""
    _validate_max_attempts(max_attempts)
    last_error: Exception | None = None

    for attempt in range(1, max_attempts + 1):
        start = time.perf_counter()
        try:
            resp = _create_completion(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                tools=tools,
            )
            elapsed_ms = int((time.perf_counter() - start) * 1000)
            _log_success(resp, attempt=attempt, elapsed_ms=elapsed_ms)

            if full_info:
                return resp
            if tools is not None:
                return resp.choices[0].message.tool_calls
            return resp.choices[0].message.content or ""
        except Exception as exc:
            elapsed_ms = int((time.perf_counter() - start) * 1000)
            if not is_retryable(exc):
                logger.warning(
                    "llm_call fail-fast type=%s elapsed_ms=%s",
                    type(exc).__name__,
                    elapsed_ms,
                )
                raise

            last_error = exc
            logger.warning(
                "llm_call retry type=%s attempt=%s/%s elapsed_ms=%s",
                type(exc).__name__,
                attempt,
                max_attempts,
                elapsed_ms,
            )
            if attempt < max_attempts:
                time.sleep((2 ** (attempt - 1)) + 0.2)

    raise RuntimeError(
        f"模型调用失败，已尝试 {max_attempts} 次"
    ) from last_error


def stream_chat(
    messages: list[dict[str, Any]],
    temperature: float = 0.2,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> Iterator[str]:
    """流式输出文本片段。

    注意：流式请求不自动重试。连接在输出中途断开时重试会重复输出。
    """
    yield from stream_chat_with_metrics(
        messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def stream_chat_with_metrics(
    messages: list[dict[str, Any]],
    temperature: float = 0.2,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    include_usage: bool = False,
) -> Iterator[str]:
    """流式输出文本，并在结束时记录耗时及可选 Token 用量。"""
    start = time.perf_counter()
    first_token_ms: int | None = None
    usage = None

    try:
        stream = _create_completion(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
            include_usage=include_usage,
        )
        for chunk in stream:
            # include_usage 的统计 chunk 可能没有 choices。
            if getattr(chunk, "usage", None) is not None:
                usage = chunk.usage

            if not chunk.choices:
                continue

            content = chunk.choices[0].delta.content
            if isinstance(content, str) and content:
                if first_token_ms is None:
                    first_token_ms = int((time.perf_counter() - start) * 1000)
                yield content

        elapsed_ms = int((time.perf_counter() - start) * 1000)
        logger.info(
            "llm_stream ok model=%s elapsed_ms=%s first_token_ms=%s "
            "prompt_tokens=%s completion_tokens=%s",
            settings.llm_model,
            elapsed_ms,
            first_token_ms,
            usage.prompt_tokens if usage else None,
            usage.completion_tokens if usage else None,
        )
    except Exception as exc:
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        logger.warning(
            "llm_stream failed type=%s elapsed_ms=%s",
            type(exc).__name__,
            elapsed_ms,
        )
        raise

def stream_chat_with_tools(
    messages: list[dict[str, Any]],
    tools: list[dict],
    temperature: float = 0.2,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> Iterator[Any]:
    """流式请求模型，同时保留文本和工具调用 delta。"""

    start = time.perf_counter()

    try:
        stream = _create_completion(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            tools=tools,
            stream=True,
            include_usage=True,
        )

        for chunk in stream:
            yield chunk

        elapsed_ms = int((time.perf_counter() - start) * 1000)

        logger.info(
            "llm_stream_with_tools ok model=%s elapsed_ms=%s",
            settings.llm_model,
            elapsed_ms,
        )

    except Exception as exc:
        elapsed_ms = int((time.perf_counter() - start) * 1000)

        logger.warning(
            "llm_stream_with_tools failed type=%s elapsed_ms=%s",
            type(exc).__name__,
            elapsed_ms,
        )
        raise

if __name__ == "__main__":
    demo_messages = [
        {"role": "system", "content": "你是一个乐于助人的历史老师。"},
        {"role": "user", "content": "用三句话讲述美国历史。"},
    ]
    print(chat_with_metrics(demo_messages,full_info=True))
