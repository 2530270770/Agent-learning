import json

import pytest

from scripts.evaluate_retrieval import load_dataset


def test_load_dataset_reads_jsonl(tmp_path):
    dataset_path = tmp_path / "rag_qa.jsonl"
    source_path = tmp_path / "guide.pdf"
    source_path.write_bytes(b"test pdf placeholder")
    dataset_path.write_text(
        json.dumps(
            {
                "id": "q1",
                "query": "奖学金申请条件是什么？",
                "relevant_items": [{"source": str(source_path), "page": 2}],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    rows = load_dataset(dataset_path)

    assert len(rows) == 1
    assert rows[0]["query"] == "奖学金申请条件是什么？"


def test_load_dataset_rejects_todo_source(tmp_path):
    dataset_path = tmp_path / "rag_qa.jsonl"
    dataset_path.write_text(
        json.dumps(
            {
                "id": "q-todo",
                "query": "问题",
                "relevant_items": [{"source": "TODO: replace me", "section": "待补充"}],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="TODO"):
        load_dataset(dataset_path)


def test_load_dataset_rejects_invalid_json(tmp_path):
    dataset_path = tmp_path / "rag_qa.jsonl"
    dataset_path.write_text("{invalid json}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="不是合法 JSON"):
        load_dataset(dataset_path)
