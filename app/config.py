from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: str
    openai_base_url: str | None = None
    llm_model: str
    # DeepSeek 思考模式开关；默认关闭，避免简单任务消耗额外推理 Token。
    llm_thinking_enabled: bool = False
    app_env: str = "dev"
    log_level: str = "INFO"
    tavily_api_key: str


settings = Settings()
