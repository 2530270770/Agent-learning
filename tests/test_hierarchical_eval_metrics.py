from eval.retrieval.metrics import (
    parent_context_retrieval_metrics,
    retrieval_metrics,
)


def test_parent_context_metric_counts_l1_document_as_covering_annotated_section():
    relevant = [{"source": "guide.md", "section": "Root > Networking > Pod"}]
    retrieved = [{
        "source": "guide.md",
        "section_path": None,
        "chunk_level": 1,
        "content": "full document",
    }]

    assert retrieval_metrics(retrieved, relevant, k=1)["recall"] == 0.0
    assert parent_context_retrieval_metrics(retrieved, relevant, k=1)["recall"] == 1.0


def test_parent_context_metric_counts_l2_ancestor_but_not_sibling():
    relevant = [{"source": "guide.md", "section": "Root > Networking > Pod"}]
    ancestor = [{
        "source": "guide.md",
        "section_path": "Root > Networking",
        "chunk_level": 2,
    }]
    sibling = [{
        "source": "guide.md",
        "section_path": "Root > Storage",
        "chunk_level": 2,
    }]

    assert parent_context_retrieval_metrics(ancestor, relevant, k=1)["recall"] == 1.0
    assert parent_context_retrieval_metrics(sibling, relevant, k=1)["recall"] == 0.0


def test_parent_context_metric_keeps_l3_exact_section_matching():
    relevant = [{"source": "guide.md", "section": "Root > Networking > Pod"}]
    exact = [{
        "source": "guide.md",
        "section_path": "Root > Networking > Pod",
        "chunk_level": 3,
    }]
    wrong = [{
        "source": "guide.md",
        "section_path": "Root > Networking",
        "chunk_level": 3,
    }]

    assert parent_context_retrieval_metrics(exact, relevant, k=1)["recall"] == 1.0
    assert parent_context_retrieval_metrics(wrong, relevant, k=1)["recall"] == 0.0
