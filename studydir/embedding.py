import numpy as np
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()

model = SentenceTransformer("BAAI/bge-small-zh-v1.5")
texts = [
    "如何申请奖学金？",
    "奖学金申请流程是什么？",
    "今天天气怎么样？",
    "苹果手机的拍照功能介绍。",
    "苹果公司的发展历史。",
    "苹果水果的营养价值。"
]
vecs = model.encode(texts, normalize_embeddings=True)

sim = vecs @ vecs.T # 由于已经归一化,所以点积就是遇余弦相似度
print(np.round(sim, 3)) # 表示保留三位小数
# print(vecs)