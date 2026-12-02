import json
from pathlib import Path

import faiss
import numpy as np


class VectorStore:
    def __init__(self, index_path: str, meta_path: str):
        self.index = faiss.read_index(index_path)
        self.meta = [
            json.loads(line)
            for line in Path(meta_path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    @classmethod
    def build(cls, vectors: np.ndarray, meta: list[dict], index_path: str, meta_path: str):
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors.astype("float32"))
        faiss.write_index(index, index_path)
        Path(meta_path).write_text(
            "\n".join(json.dumps(m, ensure_ascii=False) for m in meta),
            encoding="utf-8",
        )
        return cls(index_path, meta_path)

    def search(self, query_vec: np.ndarray, top_k: int = 5, min_score: float = 0.0):
        scores, ids = self.index.search(query_vec.astype("float32"), top_k)
        results = []
        for score, idx in zip(scores[0], ids[0]):
            if idx == -1 or score < min_score:
                continue
            item = dict(self.meta[idx])
            item["score"] = float(score)
            results.append(item)
        return results