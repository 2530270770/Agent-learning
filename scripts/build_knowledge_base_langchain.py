"""Build a persistent LangChain FAISS index from data/raw/knowledge."""
from pathlib import Path

from app.langchain_version.knowledge import build_vector_store, load_and_split

SOURCE_DIR = Path("data/raw/knowledge")
INDEX_DIR = Path("data/index/langchain_faiss")


def main() -> None:
    print("正在加载并切分知识文档...")
    documents = load_and_split(SOURCE_DIR, chunk_size=500, chunk_overlap=80)
    print(f"Chunk 数量：{len(documents)}")
    if not documents:
        print(f"没有在 {SOURCE_DIR} 中找到可用文档")
        return
    print("正在构建 LangChain FAISS 索引...")
    build_vector_store(documents, INDEX_DIR)
    print(f"知识库构建完成：{INDEX_DIR}")


if __name__ == "__main__":
    main()
