
from app.llm import chat_with_metrics as chat

from pydantic import BaseModel, Field, ValidationError
import json
from pathlib import Path


systemprompt = """
你是一个新闻信息提取小助手，请从用户发送的新闻中提取事件信息。
请严格输出 JSON 格式，不要 Markdown，不要解释。
字段：
name（人物/主体）、
time（时间，没有就 null）、
location（地点，没有就 null）、
event（发生了什么，最多三句话）。
"""


class NewsInfo(BaseModel):
    name: str = Field(min_length=1)
    time: str | None = None
    location: str | None = None
    event: str = Field(min_length=1)


def extract_info(info: str):
    messages = [
        {"role": "system", "content": systemprompt},
        {"role": "user", "content": info}
    ]

    return chat(messages=messages)


def load_dataset(file_path: Path) -> list:
    """读取 JSONL 测试数据集。"""

    dataset = []

    with file_path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue

            try:
                item = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(
                    f"第 {line_number} 行 JSON 格式错误：{e}"
                ) from e

            dataset.append(item)

    return dataset


def evaluate():
    """批量评估新闻信息提取效果。"""

    project_root = Path(__file__).resolve().parent.parent

    dataset_path = (
        project_root / "eval" / "datasets" / "news_20.jsonl"
    )

    dataset = load_dataset(dataset_path)

    total = len(dataset)
    success = 0
    failed = 0

    print(f"共加载 {total} 条测试数据\n")

    for index, item in enumerate(dataset, start=1):
        news = item["news"]

        print(f"========== 第 {index}/{total} 条 ==========")

        try:
            # 调用大模型提取信息
            response = extract_info(news)

            # 将 JSON 字符串转换为 Pydantic 对象
            result = NewsInfo.model_validate_json(response)

            success += 1

            print(f"主体：{result.name}")
            print(f"时间：{result.time}")
            print(f"地点：{result.location}")
            print(f"事件：{result.event}")

        except (ValidationError, ValueError, TypeError) as e:
            failed += 1
            print(f"提取失败：{e}")

        except Exception as e:
            failed += 1
            print(f"调用失败：{e}")

        print()

    # 统计结果
    print("=" * 40)
    print("评估结果")
    print("=" * 40)
    print(f"总样本数：{total}")
    print(f"成功提取：{success}")
    print(f"提取失败：{failed}")

    if total > 0:
        print(f"提取成功率：{success / total:.2%}")


if __name__ == "__main__":
    evaluate()
