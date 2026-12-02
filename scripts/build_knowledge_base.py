
from pathlib import Path

from app.knowledge.VectorStore import VectorStore
from app.knowledge.embeddings import EmbeddingModel
from app.knowledge.loader import load_documents
from app.knowledge.splitter import split_documents


# 原始知识文档目录
SOURCE_DIR = Path("data/raw/knowledge")

# 向量数据库保存目录
INDEX_DIR = Path("data/index")

INDEX_PATH = INDEX_DIR / "knowledge.faiss"
META_PATH = INDEX_DIR / "knowledge.jsonl"


def main():
    # 1. 加载原始文档
    print("正在加载知识文档...")
    documents = load_documents(SOURCE_DIR)
    print(f"加载文档数量：{len(documents)}")

    if not documents:
        print("没有找到可用的知识文档")
        return

    # 2. 切分 Chunk
    print("正在切分文档...")
    chunks = split_documents(
        documents,
        chunk_size=500,
        chunk_overlap=80,
    )
    print(f"生成 Chunk 数量：{len(chunks)}")

    if not chunks:
        print("没有生成有效的 Chunk")
        return

    # 3. 加载 Embedding 模型
    print("正在加载 Embedding 模型...")
    embedding_model = EmbeddingModel()

    # 4. 将所有 Chunk 转换成向量
    print("正在生成文档向量...")
    texts = [chunk.content for chunk in chunks]
    vectors = embedding_model.encode_documents(texts)

    print(f"向量形状：{vectors.shape}")
    print(f"向量数据类型：{vectors.dtype}")

    # 5. 整理 metadata
    # 必须保存 content，否则检索后无法拿到原始文本
    metadata = []

    for chunk in chunks:
        item = chunk.metadata.copy()
        item["content"] = chunk.content
        metadata.append(item)

    # 6. 保存 FAISS 索引和 metadata
    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    print("正在构建 FAISS 索引...")
    VectorStore.build(
        vectors=vectors,
        meta=metadata,
        index_path=str(INDEX_PATH),
        meta_path=str(META_PATH),
    )

    print("\n知识库构建完成！")
    print(f"FAISS 索引：{INDEX_PATH}")
    print(f"Metadata：{META_PATH}")
    print(f"向量数量：{len(metadata)}")


if __name__ == "__main__":
    main()
