from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .config import settings
from .utils import load_jsonl


@dataclass
class RetrievedDoc:
    text: str
    path: str
    doc_id: str
    chunk_id: str
    score: float


class Retriever:
    def __init__(self, index_dir: Path | None = None):
        self.index_dir = Path(index_dir or settings.index_dir)
        self.index_path = self.index_dir / "index.faiss"
        self.meta_path = self.index_dir / "meta.jsonl"
        self.cfg_path = self.index_dir / "config.json"
        self._index: Any = None
        self._emb_model: Any = None
        self._meta: list[dict] = []
        self._dim = 0

    def load(self):
        self._meta = load_jsonl(self.meta_path)
        cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        self._dim = int(cfg["dim"]) if "dim" in cfg else 384
        self._emb_model_name = cfg.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2")

        # lazy import
        import faiss  # type: ignore
        from sentence_transformers import SentenceTransformer

        self._index = faiss.read_index(str(self.index_path))
        self._emb_model = SentenceTransformer(self._emb_model_name)
        return self

    def _encode(self, text: str) -> np.ndarray:
        assert self._emb_model is not None
        v = self._emb_model.encode([text], convert_to_numpy=True, normalize_embeddings=True)
        return v.astype(np.float32)

    def search(self, query: str, k: int | None = None) -> list[RetrievedDoc]:
        if self._index is None or self._emb_model is None:
            self.load()
        assert self._index is not None
        k = k or settings.top_k
        q = self._encode(query)
        scores, idx = self._index.search(q, k)
        idx = idx[0]
        scores = scores[0]
        out: list[RetrievedDoc] = []
        for i, sc in zip(idx, scores):
            if i < 0 or i >= len(self._meta):
                continue
            m = self._meta[i]
            out.append(
                RetrievedDoc(
                    text=m["text"],
                    path=m["path"],
                    doc_id=m["doc_id"],
                    chunk_id=m["chunk_id"],
                    score=float(sc),
                )
            )
        return out
