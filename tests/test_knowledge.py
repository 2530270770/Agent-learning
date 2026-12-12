
from app.knowledge.loader import load_documents
from app.knowledge.splitter import split_documents


def test_load_txt(tmp_path):
    """测试 TXT 文件加载。"""
    file_path = tmp_path / "test.txt"
    file_path.write_text(
        "这是第一段知识库内容。\n这是第二段知识库内容。",
        encoding="utf-8",
    )

    documents = load_documents(file_path)

    assert len(documents) == 1
    assert "第一段" in documents[0].content
    assert documents[0].metadata["source"] == str(file_path)


def test_load_directory(tmp_path):
    """测试目录批量加载。"""
    (tmp_path / "a.txt").write_text("文档 A", encoding="utf-8")
    (tmp_path / "b.txt").write_text("文档 B", encoding="utf-8")
    (tmp_path / "ignore.md").write_text("不支持的文件", encoding="utf-8")

    documents = load_documents(tmp_path)

    # Markdown 是当前加载器支持的格式，不应被目录扫描忽略。
    assert len(documents) == 3
    assert any("不支持的文件" in document.content for document in documents)


def test_split_documents(tmp_path):
    """测试文档切分和元数据保留。"""
    file_path = tmp_path / "long.txt"
    file_path.write_text("这是一个知识库测试句子。" * 100, encoding="utf-8")

    documents = load_documents(file_path)

    chunks = split_documents(
        documents,
        chunk_size=100,
        chunk_overlap=20,
    )

    assert len(chunks) > 1

    for chunk in chunks:
        assert chunk.content.strip()
        assert chunk.metadata["source"] == str(file_path)
        assert "chunk_index" in chunk.metadata
