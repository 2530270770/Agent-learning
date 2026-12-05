"""LangChain model construction.

The native OpenAI SDK implementation in app.llm remains available for provider-specific
features and detailed token/latency metrics.
"""
from langchain_openai import ChatOpenAI

from app.config import settings


def get_chat_model(*, streaming: bool = False) -> ChatOpenAI:
    """Create a ChatOpenAI client for the configured OpenAI-compatible endpoint."""
    return ChatOpenAI(
        model=settings.llm_model,
        use_responses_api=False,
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        timeout=60.0,
        max_retries=2,
        temperature=0.2,
        streaming=streaming,
        extra_body={
            "thinking": {
                "type": "enabled" if settings.llm_thinking_enabled else "disabled"
            }
        },
    )

