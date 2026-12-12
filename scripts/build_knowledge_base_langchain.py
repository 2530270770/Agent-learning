"""Build the configured FAISS or Milvus knowledge base through VectorStore."""

import argparse

from app.rag.indexing import build_knowledge_base


def parse_args():
    parser = argparse.ArgumentParser(
        description="构建可切换 FAISS / Milvus 的知识库向量索引"
    )
    parser.add_argument("--source-dir", default="data/raw/knowledge")
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--chunk-overlap", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--backend",
        choices=("faiss", "milvus"),
        default=None,
        help="覆盖 VECTOR_STORE_BACKEND；默认读取 .env",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = build_knowledge_base(
        args.source_dir,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        batch_size=args.batch_size,
        backend=args.backend,
        reset=True,
    )
    print("知识库构建完成")
    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
