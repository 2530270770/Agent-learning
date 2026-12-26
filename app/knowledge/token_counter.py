
from functools import lru_cache

from tokenizers import Tokenizer
from dotenv import load_dotenv

load_dotenv()

# 与 EmbeddingModel 默认模型保持一致，避免不同 Tokenizer 导致长度口径偏差。
TOKENIZER_REPO = "BAAI/bge-small-zh-v1.5"


@lru_cache(maxsize=1) #第一次调用时加载，后续调用直接复用
def get_tokenizer() -> Tokenizer:
    """
    加载并缓存与文档 Embedding 模型一致的 BGE Tokenizer。

    第一次调用时从 Hugging Face 下载 tokenizer.json，
    后续调用复用已经加载的 Tokenizer。
    """
    return Tokenizer.from_pretrained(TOKENIZER_REPO)


def count_tokens(text: str) -> int:
    """
    统计文本的 Token 数量；不添加特殊 Token，长度口径与 BGE 文档编码保持一致。

    不添加额外的特殊 Token。
    """
    if not text:
        return 0

    tokenizer = get_tokenizer()

    encoding = tokenizer.encode(
        text,
        add_special_tokens=False,
    )

    return len(encoding.ids)
