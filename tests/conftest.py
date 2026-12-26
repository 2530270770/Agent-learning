"""为不依赖真实凭据的单元测试提供默认配置。"""
import os


os.environ.setdefault("OPENAI_API_KEY", "test-api-key")
os.environ.setdefault("LLM_MODEL", "test-model")

os.environ.setdefault("TAVILY_API_KEY", "test-tavily-key")


# 单元测试使用确定性的字符计数替身，避免依赖 Hugging Face 网络下载。
import pytest

from app.knowledge import token_counter


class _FakeEncoding:
    def __init__(self, text: str):
        self.ids = list(text)


class _FakeTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False):
        return _FakeEncoding(text)


@pytest.fixture(autouse=True)
def use_offline_tokenizer(monkeypatch):
    monkeypatch.setattr(token_counter, "get_tokenizer", lambda: _FakeTokenizer())
