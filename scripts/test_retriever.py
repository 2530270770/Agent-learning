
from app.knowledge.VectorStore import VectorStore
from app.knowledge.embeddings import EmbeddingModel
from app.knowledge.retriever import Retriever


def main():
    # 1. 加载已经保存的向量数据库
    print("正在加载向量数据库...")

    vector_store = VectorStore(
        index_path="data/index/knowledge.faiss",
        meta_path="data/index/knowledge.jsonl",
    )

    # 2. 加载 Embedding 模型
    print("正在加载 Embedding 模型...")
    embedding_model = EmbeddingModel()

    # 3. 创建 Retriever
    retriever = Retriever(
        embedding_model=embedding_model,
        vector_store=vector_store,
    )

    # 4. 输入问题并执行检索
    query = "奖学金的申请条件是什么？"

    print(f"\n用户问题：{query}")
    print("\n开始检索...\n")

    results = retriever.retrieve(
        query=query,
        top_k=5,
        min_score=0.0,
    )

    # 5. 展示检索结果
    print(f"检索到 {len(results)} 条结果\n")

    for i, item in enumerate(results, start=1):
        print("=" * 60)
        print(f"结果 {i}")
        print(f"相似度：{item['score']:.4f}")
        print(f"来源：{item.get('source', '未知')}")

        if "page" in item:
            print(f"页码：{item['page']}")

        print(f"Chunk 编号：{item.get('chunk_index', '未知')}")
        print(f"正文：\n{item.get('content', '缺少 content 字段')}")
        print()


if __name__ == "__main__":
    main()
