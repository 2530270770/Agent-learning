"""Build the configured FAISS or Milvus knowledge base through VectorStore."""

import argparse

from app.config import settings
from app.rag.indexing import build_knowledge_base


def parse_args():
    parser = argparse.ArgumentParser(
        description="构建可切换 FAISS / Milvus 的知识库向量索引"
    )
    parser.add_argument("--source-dir", default="data/raw/knowledge")
    parser.add_argument("--chunk-size", type=int, default=450, help="每个 Chunk 的 Token 上限（BGE Tokenizer）")
    parser.add_argument("--chunk-overlap", type=int, default=64, help="相邻 Chunk 重叠的 Token 数")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--backend",
        choices=("faiss", "milvus"),
        default=None,
        help="覆盖 VECTOR_STORE_BACKEND；默认读取 .env",
    )
    parser.add_argument(
        "--bm25", action="store_true",
        help="构建独立的 Milvus BM25 Sparse Collection",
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
        collection_name=(
            settings.milvus_sparse_collection_name
            if args.bm25 else None
        ),
        enable_bm25=args.bm25,
        reset=True,
    )
    print("知识库构建完成")
    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
