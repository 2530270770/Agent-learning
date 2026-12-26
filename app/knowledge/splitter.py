
from dataclasses import dataclass, field

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.knowledge.token_counter import count_tokens

from app.knowledge.loader import KnowledgeDocument
import re

@dataclass
class KnowledgeChunk:
    """知识库中的一个文本片段。"""

    content: str
    metadata: dict = field(default_factory=dict)

def _split_markdown_sections(text: str) -> list[tuple[str, str]]:
    """按照 Markdown 标题划分章节，保留完整标题路径和代码块。"""

    sections = []
    heading_stack = []
    current_content = []

    # 匹配 Markdown 标题：# 到 ######，后面必须有空格
    heading_pattern = re.compile(r"^(#{1,6})\s+(.+?)\s*$")

    # 匹配 Markdown 围栏代码块：``` 或 ~~~
    code_fence_pattern = re.compile(r"^\s*(`{3,}|~{3,})")

    in_code_block = False
    code_fence = None

    for line in text.splitlines():
        stripped = line.strip()

        # 判断是否为代码块围栏
        fence_match = code_fence_pattern.match(line)

        if fence_match:
            fence = fence_match.group(1)

            if not in_code_block:
                # 进入代码块
                in_code_block = True
                code_fence = fence
            elif (
                fence[0] == code_fence[0]
                and len(fence) >= len(code_fence)
            ):
                # 退出代码块
                in_code_block = False
                code_fence = None

            current_content.append(line)
            continue

        # 代码块内部不识别 Markdown 标题
        if in_code_block:
            current_content.append(line)
            continue

        # 识别 Markdown 标题
        match = heading_pattern.match(stripped)

        if match:
            hashes, heading = match.groups()
            level = len(hashes)

            # 保存上一章节
            if current_content:
                section = " > ".join(heading_stack)
                sections.append(
                    (section, "\n".join(current_content))
                )
                current_content = []

            # 更新标题层级
            heading_stack = heading_stack[:level - 1]
            heading_stack.append(heading)

        else:
            current_content.append(line)

    # 保存最后一个章节
    if current_content:
        section = " > ".join(heading_stack)
        sections.append(
            (section, "\n".join(current_content))
        )

    return sections



def split_documents(
    documents: list[KnowledgeDocument],
    chunk_size: int = 450,
    chunk_overlap: int = 64,
) -> list[KnowledgeChunk]:
    """
    将文档切分为多个 Chunk。

    支持 TXT、Markdown、PDF、DOCX。
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于 0")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap 必须大于等于 0 且小于 chunk_size")

    chunks = []

    for document in documents:
        source = document.metadata.get("source", "")
        is_markdown = source.lower().endswith((".md", ".markdown"))

        # Markdown 按章节处理，其他格式整体处理
        if is_markdown:
            sections = _split_markdown_sections(document.content)
        else:
            sections = [("", document.content)]

        for section, content in sections:
            # 每个 Chunk 都会附带章节路径，因此把前缀计入 Token 预算。
            prefix = f"【{section}】\n" if section else ""
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
                length_function=lambda text, prefix=prefix: count_tokens(prefix + text),
            )
            texts = splitter.split_text(content)

            for text in texts:
                if not text.strip():
                    continue

                metadata = document.metadata.copy()
                metadata["chunk_index"] = len(chunks)

                if section:
                    metadata["section"] = section

                chunk_content = f"{prefix}{text}"

                chunks.append(
                    KnowledgeChunk(
                        content=chunk_content,
                        metadata=metadata,
                    )
                )

    return chunks
