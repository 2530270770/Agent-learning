"""为不依赖真实凭据的单元测试提供默认配置。"""
import os


os.environ.setdefault("OPENAI_API_KEY", "test-api-key")
os.environ.setdefault("LLM_MODEL", "test-model")

os.environ.setdefault("TAVILY_API_KEY", "test-tavily-key")
