
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf
from docx import Document as DocxDocument


@dataclass
class KnowledgeDocument:
    """统一的知识库文档结构。"""

    content: str
    metadata: dict = field(default_factory=dict)


SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".pdf", ".docx"}


def load_txt(path: Path) -> list[KnowledgeDocument]:
    """读取 TXT 文件。"""
    content = path.read_text(encoding="utf-8-sig")

    if not content.strip():
        return []

    return [
        KnowledgeDocument(
            content=content,
            metadata={"source": str(path)},
        )
    ]

def load_markdown(path: Path) -> list[KnowledgeDocument]:
    """读取 Markdown 文件。"""
    content = path.read_text(encoding="utf-8-sig")

    if not content.strip():
        return []

    return [
        KnowledgeDocument(
            content=content,
            metadata={"source": str(path)},
        )
    ]

def load_pdf(path: Path) -> list[KnowledgeDocument]:
    """读取 PDF 文件，每一页单独生成一个文档。"""
    documents = []

    with pymupdf.open(path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            content = page.get_text()

            if not content.strip():
                continue

            documents.append(
                KnowledgeDocument(
                    content=content,
                    metadata={
                        "source": str(path),
                        "page": page_number,
                    },
                )
            )

    return documents


def load_docx(path: Path) -> list[KnowledgeDocument]:
    """读取 DOCX 文件。"""
    doc = DocxDocument(path)

    content = "\n".join(
        paragraph.text
        for paragraph in doc.paragraphs
        if paragraph.text.strip()
    )

    if not content.strip():
        return []

    return [
        KnowledgeDocument(
            content=content,
            metadata={"source": str(path)},
        )
    ]


def load_file(path: Path) -> list[KnowledgeDocument]:
    """根据文件扩展名选择对应的加载方式。"""
    suffix = path.suffix.lower()

    if suffix == ".txt":
        return load_txt(path)

    if suffix == ".pdf":
        return load_pdf(path)

    if suffix == ".docx":
        return load_docx(path)

    if suffix in {".md", ".markdown"}:
        return load_markdown(path)

    raise ValueError(f"不支持的文件格式：{suffix}")


def load_documents(path: str | Path) -> list[KnowledgeDocument]:
    """
    加载单个文件或目录中的所有支持格式的文件。

    目录会递归扫描 TXT、PDF、DOCX 文件。
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"文件或目录不存在：{path}")

    if path.is_file():
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"不支持的文件格式：{path.suffix}")

        return load_file(path)

    documents = []

    files = sorted(
        file
        for file in path.rglob("*")
        if file.is_file()
        and file.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    for file in files:
        documents.extend(load_file(file))

    return documents
