
import json
from pathlib import Path

from app.llm import chat_with_metrics
from typing import Literal
from pydantic import BaseModel, Field

SYSTEM_PROMPT = """
你是一个客户反馈分类器。你的任务是把反馈分到唯一一个类别。

类别定义：
- 产品问题：商品质量、功能、规格、使用方法
- 订单问题：下单、支付、物流、配送、发票
- 售后问题：退换货、维修、退款、投诉处理
- 其他问题：无法归入以上三类，或信息不足

判断规则：
1. 只选一个类别。
2. 如果同时涉及多个类别，选用户最核心的诉求。
3. 如果信息不足，选“其他问题”，并在 reason 里说明缺少什么。
4. 不要根据常识补充用户没说的信息。

只输出 JSON，不要 Markdown，不要解释。

字段：
- category: 四个类别之一
- confidence: 0 到 1
- reason: 不超过 30 字，指出关键依据
"""
class ClassificationResult(BaseModel):
    category: Literal[
        "产品问题",
        "订单问题",
        "售后问题",
        "其他问题"
    ]

    confidence: float = Field(ge=0, le=1)

    reason: str = Field(max_length=30)


def classify_feedback(feedback: str) -> str:
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": f"这是用户的实际反馈：{feedback}\n请按照要求输出。"
        }
    ]

    return chat_with_metrics(messages=messages)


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
    """批量评估客户反馈分类器。"""

    # 定位项目根目录
    project_root = Path(__file__).resolve().parent.parent

    # 测试数据集路径
    dataset_path = (
        project_root / "eval" / "datasets" / "feedback_20.jsonl"
    )

    # 读取测试数据
    dataset = load_dataset(dataset_path)

    correct = 0
    total = len(dataset)

    print(f"共加载 {total} 条测试数据\n")

    for item in dataset:
        feedback = item["feedback"]
        expected = item["expected_category"]

        # 调用大模型进行分类
        response = classify_feedback(feedback)

        result = ClassificationResult.model_validate_json(response)

        try:
            # 将模型返回的 JSON 字符串转换为 Python 字典
            # result = json.loads(response)

            predicted = result.category
            confidence = result.confidence
            reason = result.reason

        except (json.JSONDecodeError, KeyError, TypeError):
            predicted = "解析失败"
            confidence = 0
            reason = response

        # 判断预测是否正确
        is_correct = predicted == expected

        if is_correct:
            correct += 1

        print(f"ID：{item['id']}")
        print(f"反馈：{feedback}")
        print(f"标准答案：{expected}")
        print(f"模型预测：{predicted}")
        print(f"置信度：{confidence}")
        print(f"判断理由：{reason}")
        print(f"结果：{'正确' if is_correct else '错误'}")
        print("-" * 50)

    # 计算准确率
    accuracy = correct / total if total > 0 else 0

    print("\n========== 评估结果 ==========")
    print(f"测试总数：{total}")
    print(f"预测正确：{correct}")
    print(f"预测错误：{total - correct}")
    print(f"准确率：{accuracy:.2%}")


if __name__ == "__main__":
    evaluate()
