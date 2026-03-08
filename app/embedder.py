"""
app/embedder.py

Wraps sentence-transformers for consistent encoding across the project.

Model choice: all-MiniLM-L6-v2
  - 384-dim embeddings; fast enough to run CPU-only with acceptable latency
  - Strong semantic quality for short-to-medium English texts (newsgroup posts)
  - Small footprint (~80 MB) – important for a single-machine deployment
  - Well-benchmarked on STS tasks; outperforms heavier models on speed/quality tradeoff
"""

from sentence_transformers import SentenceTransformer
import numpy as np
import logging

logger = logging.getLogger(__name__)


class Embedder:
    MODEL_NAME = "all-MiniLM-L6-v2"

    def __init__(self):
        logger.info(f"Loading embedding model: {self.MODEL_NAME}")
        self.model = SentenceTransformer(self.MODEL_NAME)
        self.dim = 384

    def encode(self, text: str) -> np.ndarray:
        """Encode a single string → L2-normalised float32 numpy vector."""
        vec = self.model.encode(text, normalize_embeddings=True)
        return vec.astype(np.float32)

    def encode_batch(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        """
        Encode a list of strings in batches.
        Returns shape (N, 384), float32, L2-normalised.
        """
        logger.info(f"Encoding {len(texts)} documents in batches of {batch_size}...")
        vecs = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
        )
        return vecs.astype(np.float32)
