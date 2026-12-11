"""Tests for retrieval dataset schema and hierarchical Markdown labels."""
import json

import pytest

from scripts.evaluate_retrieval import (
    analyze_negative_dataset,
    load_dataset,
    section_exists,
)


def test_section_exists_matches_hierarchical_markdown_headings():
    content = """# Kubernetes Pod 与工作负载

## Pod 是什么

## Pod 的生命周期与临时性
"""
    assert section_exists(content, "Kubernetes Pod 与工作负载 > Pod 是什么")
    assert section_exists(
        content,
        "Kubernetes Pod 与工作负载 > Pod 的生命周期与临时性",
    )


def test_section_exists_rejects_missing_or_wrong_parent():
    content = """# Kubernetes Pod 与工作负载

## Pod 是什么

# Kubernetes Service 与服务发现

## Service 解决什么问题
"""
    assert not section_exists(content, "Kubernetes Pod 与工作负载 > Service 解决什么问题")
    assert not section_exists(content, "Kubernetes Pod 与工作负载 > 不存在的章节")


def test_section_exists_rejects_malformed_path():
    assert not section_exists("# Title\\n\\n## Child\\n", "Title > ")
    assert not section_exists("# Title\\n\\n## Child\\n", "")


def test_load_dataset_accepts_positive_and_negative_samples(tmp_path):
    source = tmp_path / "knowledge.md"
    source.write_text("# Guide\\n\\n## Supported topic\\nEvidence.\\n", encoding="utf-8")
    dataset = tmp_path / "dataset.jsonl"
    rows = [
        {
            "id": "positive-1",
            "query": "Explain supported topic",
            "answerable": True,
            "relevant_items": [
                {"source": str(source), "section": "Guide > Supported topic"}
            ],
        },
        {
            "id": "negative-1",
            "query": "Explain an unsupported topic",
            "answerable": False,
            "negative_type": "near_domain",
            "negative_reason": "The corpus does not cover this topic.",
            "relevant_items": [],
        },
    ]
    dataset.write_text(
        "\\n".join(json.dumps(row) for row in rows) + "\\n",
        encoding="utf-8",
    )

    loaded = load_dataset(dataset)
    assert len(loaded) == 2
    assert loaded[0]["answerable"] is True
    assert loaded[1]["answerable"] is False


def test_load_dataset_rejects_negative_sample_with_relevant_labels(tmp_path):
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text(
        json.dumps({
            "id": "negative-1",
            "query": "Unsupported question",
            "answerable": False,
            "negative_type": "out_of_domain",
            "negative_reason": "Not covered.",
            "relevant_items": [{"source": "missing.md", "section": "A > B"}],
        }),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="负样本 relevant_items 必须为空数组"):
        load_dataset(dataset)


def test_negative_analysis_reports_false_positive_and_abstention_rates():
    dataset = [
        {
            "id": "n1",
            "query": "q1",
            "negative_type": "near_domain",
            "negative_reason": "not covered",
        },
        {
            "id": "n2",
            "query": "q2",
            "negative_type": "out_of_domain",
            "negative_reason": "not covered",
        },
    ]
    raw = [
        [{"source": "a.md", "section": "A", "score": 0.72, "content": "A"}],
        [{"source": "b.md", "section": "B", "score": 0.31, "content": "B"}],
    ]
    filtered = [raw[0], []]

    result = analyze_negative_dataset(dataset, raw, filtered, [1, 3])
    assert result["metrics"]["1"]["false_positive_rate"] == 0.5
    assert result["metrics"]["1"]["abstention_rate"] == 0.5
    assert result["per_query"][0]["category"] == "false_positive"
    assert result["per_query"][1]["category"] == "abstained"
