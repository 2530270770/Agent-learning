import json
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-zh-v1.5"
QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："

model = SentenceTransformer(MODEL_NAME, device="cpu")

texts = [line.strip() for line in Path("data/raw/faq.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
doc_vecs = model.encode(
    texts,
    batch_size=32,
    normalize_embeddings=True,
    show_progress_bar=True,
).astype("float32")

np.save("data/index/embeddings.npy", doc_vecs)
Path("data/index/metadata.jsonl").write_text(
    "\n".join(json.dumps({"id": i, "text": t}, ensure_ascii=False) for i, t in enumerate(texts)),
    encoding="utf-8",
)

query = "人工智能？"
query_vec = model.encode([QUERY_INSTRUCTION + query], normalize_embeddings=True).astype("float32")
scores = (doc_vecs @ query_vec[0])
top = np.argsort(scores)[-10:][::-1]

for i in top:
    print(f"{scores[i]:.3f}\t{texts[i]}")