"""
app/vector_store.py

A lightweight vector store built around FAISS for approximate nearest-neighbour search.

Why FAISS?
  - Designed specifically for dense-vector similarity search; far faster than brute-force
    numpy dot-product at scale (100k+ docs).
  - IndexFlatIP (inner product on L2-normalised vectors == cosine similarity) gives
    exact results without quantisation artifacts – acceptable for ~20k documents.
  - No server process needed; runs in-process and serialises to a single file.

Alternative considered: Annoy – simpler API but less battle-tested at this scale and
lacks the filtering capabilities we might want later.
"""

import faiss
import numpy as np
import pickle
import os
import logging
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)


class VectorStore:
    def __init__(self, dim: int = 384):
        self.dim = dim
        # IndexFlatIP: exact inner-product search.
        # Because embeddings are L2-normalised, inner-product == cosine similarity.
        self.index = faiss.IndexFlatIP(dim)
        self.documents: List[Dict[str, Any]] = []  # parallel list to FAISS index

    # ── Ingestion ─────────────────────────────────────────────────────────────
    def add(self, vectors: np.ndarray, docs: List[Dict[str, Any]]) -> None:
        """
        Add vectors and their associated metadata.
        vectors: shape (N, dim), float32, L2-normalised
        docs:    list of dicts with at least {"text": str, "category": str, ...}
        """
        assert vectors.shape[1] == self.dim, "Dimension mismatch"
        assert vectors.shape[0] == len(docs), "Vectors and docs length mismatch"
        self.index.add(vectors)
        self.documents.extend(docs)
        logger.info(f"VectorStore now has {self.index.ntotal} vectors.")

    # ── Search ────────────────────────────────────────────────────────────────
    def search(
        self,
        query_vec: np.ndarray,
        top_k: int = 5,
        category_filter: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Return top_k most similar documents.
        Optionally filter by category (post-retrieval, since FAISS IndexFlatIP
        doesn't support metadata filters natively).
        """
        if self.index.ntotal == 0:
            return []

        q = query_vec.reshape(1, -1).astype(np.float32)
        # Over-fetch when filtering so we can still return top_k after pruning
        fetch_k = min(top_k * 10, self.index.ntotal) if category_filter else top_k
        scores, indices = self.index.search(q, fetch_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            doc = dict(self.documents[idx])
            doc["_score"] = float(score)
            if category_filter and doc.get("category") != category_filter:
                continue
            results.append(doc)
            if len(results) == top_k:
                break

        return results

    # ── Persistence ───────────────────────────────────────────────────────────
    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        faiss.write_index(self.index, path + ".faiss")
        with open(path + ".meta.pkl", "wb") as f:
            pickle.dump(self.documents, f)
        logger.info(f"VectorStore saved to {path}")

    def load(self, path: str) -> None:
        self.index = faiss.read_index(path + ".faiss")
        with open(path + ".meta.pkl", "rb") as f:
            self.documents = pickle.load(f)
        logger.info(f"VectorStore loaded: {self.index.ntotal} vectors.")

    def __len__(self):
        return self.index.ntotal
