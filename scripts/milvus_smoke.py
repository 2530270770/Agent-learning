"""Real Milvus smoke test for insert, exact search, and restart persistence."""

from __future__ import annotations

import argparse

from app.config import settings
from app.rag.contracts import VectorRecord
from app.rag.vector_store import MilvusVectorStore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="验证真实 Milvus Dense Collection")
    parser.add_argument(
        "--mode",
        choices=("write", "verify"),
        required=True,
        help="write 写入固定测试向量；verify 只查询已有数据（用于重启后验证）",
    )
    parser.add_argument(
        "--collection",
        default=f"{settings.milvus_collection_name}_smoke",
        help="独立测试 Collection，默认不触碰正式知识库",
    )
    return parser.parse_args()


def _records() -> list[VectorRecord]:
    return [
        VectorRecord(
            id="milvus-smoke-x",
            embedding=[1.0, 0.0, 0.0],
            payload={
                "document_id": "milvus-smoke",
                "document_version_id": "milvus-smoke-v1",
                "content": "milvus smoke vector on x axis",
                "source": "milvus-smoke",
                "chunk_index": 0,
                "chunk_level": 1,
                "content_hash": "smoke-x",
            },
        ),
        VectorRecord(
            id="milvus-smoke-y",
            embedding=[0.0, 1.0, 0.0],
            payload={
                "document_id": "milvus-smoke",
                "document_version_id": "milvus-smoke-v1",
                "content": "milvus smoke vector on y axis",
                "source": "milvus-smoke",
                "chunk_index": 1,
                "chunk_level": 1,
                "content_hash": "smoke-y",
            },
        ),
    ]


def main() -> None:
    args = parse_args()
    store = MilvusVectorStore(
        uri=settings.milvus_uri,
        collection_name=args.collection,
        dimension=3,
        metric_type="IP",
    )
    try:
        if args.mode == "write":
            # Upsert makes the write phase safe to rerun.
            store.update(_records())
            store.flush()
            print(f"写入完成：collection={args.collection}, records=2")
            print("下一步：重启 Milvus standalone，再运行 --mode verify。")
            return

        hits_x = store.search([1.0, 0.0, 0.0], top_k=2)
        hits_y = store.search([0.0, 1.0, 0.0], top_k=2)
        if not hits_x or hits_x[0].id != "milvus-smoke-x":
            raise RuntimeError(f"X 轴向量检索失败：{[hit.id for hit in hits_x]}")
        if not hits_y or hits_y[0].id != "milvus-smoke-y":
            raise RuntimeError(f"Y 轴向量检索失败：{[hit.id for hit in hits_y]}")
        print(f"查询验证通过：collection={args.collection}")
        print(f"query_x top1={hits_x[0].id}, score={hits_x[0].score:.4f}")
        print(f"query_y top1={hits_y[0].id}, score={hits_y[0].score:.4f}")
        print("如果本次运行发生在容器重启之后，则数据持久化验证通过。")
    finally:
        store.close()


if __name__ == "__main__":
    main()
