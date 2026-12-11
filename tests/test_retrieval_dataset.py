"""Tests for hierarchical Markdown section labels in retrieval datasets."""
from scripts.evaluate_retrieval import section_exists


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
    assert not section_exists("# Title\n\n## Child\n", "Title > ")
    assert not section_exists("# Title\n\n## Child\n", "")
