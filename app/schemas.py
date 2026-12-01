
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field


class ClassificationResult(BaseModel):
    """客户反馈分类结果。"""

    model_config = ConfigDict(extra="forbid")

    category: Literal[
        "产品问题",
        "订单问题",
        "售后问题",
        "其他问题",
    ]
    confidence: float = Field(ge=0, le=1)
    reason: str = Field(max_length=30)


class KeywordResult(BaseModel):
    """关键词提取结果。"""

    model_config = ConfigDict(extra="forbid") # 禁止传入模型中未定义的字段

    keywords: list[
        Annotated[str, Field(min_length=1, max_length=30)]
    ] = Field(min_length=1, max_length=10)


class NewsInfo(BaseModel):
    """新闻信息抽取结果。"""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, description="人物或事件主体")
    time: str | None = Field(default=None, description="事件发生时间")
    location: str | None = Field(default=None, description="事件发生地点")
    event: str = Field(min_length=1, description="事件内容")
