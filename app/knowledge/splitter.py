
from dataclasses import dataclass, field

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.knowledge.loader import KnowledgeDocument


@dataclass
class KnowledgeChunk:
    """知识库中的一个文本片段。"""

    content: str
    metadata: dict = field(default_factory=dict)


def split_documents(
    documents: list[KnowledgeDocument],
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> list[KnowledgeChunk]:
    """
    将文档切分为多个 Chunk。

    chunk_size:
        每个 Chunk 的目标最大字符数。

    chunk_overlap:
        相邻 Chunk 之间重叠的字符数。
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于 0")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap 必须大于等于 0 且小于 chunk_size")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
        length_function=len,
    )

    chunks = []

    for document in documents:
        texts = splitter.split_text(document.content)

        for index, text in enumerate(texts):
            if not text.strip():
                continue

            metadata = document.metadata.copy()
            metadata["chunk_index"] = index

            chunks.append(
                KnowledgeChunk(
                    content=text,
                    metadata=metadata,
                )
            )

    return chunks
