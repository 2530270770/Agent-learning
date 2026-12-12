"""Build a reproducible LangChain FAISS index from the knowledge corpus."""
import argparse
import json
from pathlib import Path

from app.knowledge.embeddings import EmbeddingModel
from app.rag.retriever import build_vector_store, load_and_split

SOURCE_DIR = Path("data/raw/knowledge")
INDEX_DIR = Path("data/index/langchain_faiss")


def parse_args():
    parser = argparse.ArgumentParser(description="构建 Markdown 感知的 FAISS Dense Retrieval 索引")
    parser.add_argument("--chunk-size", type=int, default=500, help="每个 chunk 的字符数上限，默认 500")
    parser.add_argument("--chunk-overlap", type=int, default=80, help="相邻 chunk 字符重叠量，默认 80")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.chunk_size <= 0:
        raise ValueError("--chunk-size 必须大于 0")
    if args.chunk_overlap < 0 or args.chunk_overlap >= args.chunk_size:
        raise ValueError("--chunk-overlap 必须大于等于 0 且小于 chunk-size")

    print("正在加载并切分知识文档...")
    documents = load_and_split(
        SOURCE_DIR,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
    print(f"Chunk 数量：{len(documents)}")
    if not documents:
        print(f"没有在 {SOURCE_DIR} 中找到可用文档")
        return

    print("正在构建 LangChain FAISS 索引...")
    build_vector_store(documents, INDEX_DIR)
    manifest = {
        "chunk_size": args.chunk_size,
        "chunk_overlap": args.chunk_overlap,
        "length_unit": "characters",
        "split_strategy": "markdown_heading_aware_recursive",
        "embedding_model": "BAAI/bge-small-zh-v1.5",
        "embedding_dimension": 512,
        "document_normalization": "L2",
        "query_normalization": "L2",
        "query_instruction": EmbeddingModel.QUERY_INSTRUCTION,
        "index_type": "FAISS IndexFlatIP",
        "distance_strategy": "MAX_INNER_PRODUCT",
        "chunk_count": len(documents),
        "identity_schema_version": 1,
        "chunker_version": f"recursive-char-v1:{args.chunk_size}:{args.chunk_overlap}",
    }
    manifest_path = INDEX_DIR / "index_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"知识库构建完成：{INDEX_DIR}")
    print(f"索引配置：{manifest_path}")


if __name__ == "__main__":
    main()
