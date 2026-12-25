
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

def iter_pdf(path: Path):
    """逐页读取 PDF，避免一次性将整个 PDF 文本放入内存。"""
    with pymupdf.open(path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            content = page.get_text()
            if content.strip():
                yield KnowledgeDocument(
                    content=content,
                    metadata={"source": str(path), "page": page_number},
                )


def load_pdf(path: Path) -> list[KnowledgeDocument]:
    """兼容接口：读取 PDF 文件，每一页单独生成一个文档。"""
    return list(iter_pdf(path))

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


def iter_documents(path: str | Path):
    """逐个产出文档；PDF 按页产出，适合大知识库的流式建库。"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"文件或目录不存在：{path}")
    if path.is_file():
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"不支持的文件格式：{path.suffix}")
        if path.suffix.lower() == ".pdf":
            yield from iter_pdf(path)
        else:
            yield from load_file(path)
        return

    files = sorted(
        file for file in path.rglob("*")
        if file.is_file() and file.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    for file in files:
        if file.suffix.lower() == ".pdf":
            yield from iter_pdf(file)
        else:
            yield from load_file(file)


def load_documents(path: str | Path) -> list[KnowledgeDocument]:
    """兼容接口：将流式加载结果收集为列表。"""
    return list(iter_documents(path))
