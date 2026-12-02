
from app.knowledge.embeddings import EmbeddingModel
from app.knowledge.loader import load_documents
from app.knowledge.splitter import split_documents


def main():
    # 1. 加载文档
    documents = load_documents("data/raw/knowledge")
    print("文档数量:", len(documents))

    # 2. 切分文档
    chunks = split_documents(documents)
    print("Chunk 数量:", len(chunks))

    if not chunks:
        print("知识库中没有可用文本")
        return

    # 3. 加载 Embedding 模型
    embedding = EmbeddingModel()

    # 4. 将文档转换为向量
    texts = [chunk.content for chunk in chunks]
    vectors = embedding.encode_documents(texts)

    # 5. 将用户问题转换为向量
    query_vector = embedding.encode_query(
        "奖学金的申请条件是什么？"
    )

    print("文档向量形状:", vectors.shape)
    print("Query 向量形状:", query_vector.shape)

    print("文档向量数据类型:", vectors.dtype)
    print("Query 向量数据类型:", query_vector.dtype)

    print("第一个文档向量:", vectors[0][:10])
    print("Query 向量:", query_vector[0][:10])


if __name__ == "__main__":
    main()
