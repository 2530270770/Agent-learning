"""CLI for the opt-in L1/L2/L3 hierarchical Milvus index build."""

import argparse

from app.rag.hierarchical_indexing import build_hierarchical_knowledge_base


def parse_args():
    parser = argparse.ArgumentParser(
        description="构建 PostgreSQL ParentStore + Milvus L3 的三级知识库"
    )
    parser.add_argument("--source-dir", default="data/raw/knowledge")
    parser.add_argument("--parent-chunk-size", type=int, default=2000, help="L2 Parent 的 Token 上限")
    parser.add_argument("--leaf-chunk-size", type=int, default=800, help="L3 Leaf 的 Token 上限")
    parser.add_argument("--leaf-chunk-overlap", type=int, default=100, help="相邻 L3 Leaf 重叠的 Token 数")
    parser.add_argument(
        "--embedding-batch-size", type=int, default=8,
        help="每次送入 Embedding 模型的文本数，显存紧张时可设为 4",
    )
    parser.add_argument(
        "--write-batch-size", type=int, default=32,
        help="每次写入 Milvus 的记录数",
    )
    parser.add_argument(
        "--batch-size", type=int, default=None,
        help="兼容旧参数；指定后同时覆盖 embedding/write 批次",
    )
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto",
        help="Embedding 设备，默认自动选择",
    )
    parser.add_argument(
        "--backend",
        choices=("milvus",),
        default="milvus",
        help="分层建库当前只支持 Milvus",
    )
    parser.add_argument(
        "--bm25",
        action="store_true",
        help="同时构建独立的 Milvus BM25 Sparse Collection",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = build_hierarchical_knowledge_base(
        args.source_dir,
        parent_chunk_size=args.parent_chunk_size,
        leaf_chunk_size=args.leaf_chunk_size,
        leaf_chunk_overlap=args.leaf_chunk_overlap,
        batch_size=args.batch_size,
        embedding_batch_size=args.embedding_batch_size,
        write_batch_size=args.write_batch_size,
        device=None if args.device == "auto" else args.device,
        backend=args.backend,
        build_bm25=args.bm25,
    )
    print("三级分层知识库构建完成")
    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
