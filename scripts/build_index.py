"""
scripts/build_index.py

One-time setup script:
  1. Download and clean the 20 Newsgroups dataset
  2. Embed all documents with all-MiniLM-L6-v2
  3. Fit the fuzzy GMM clustering model
  4. Persist vector store + cluster model to data/

Run from the project root:
    python scripts/build_index.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import re
import numpy as np
import logging
from sklearn.datasets import fetch_20newsgroups

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

os.makedirs("data", exist_ok=True)

# ── 1. Load dataset ───────────────────────────────────────────────────────────
logger.info("Fetching 20 Newsgroups (train + test)...")
data = fetch_20newsgroups(
    subset="all",
    remove=("headers", "footers", "quotes"),  # Remove metadata noise:
    # - headers: From/Subject lines leak category labels directly → data leakage
    # - footers: sig files / disclaimers add zero semantic signal
    # - quotes: reply chains duplicate content and inflate similar-document counts
)
texts_raw = data.data
labels = data.target
label_names = data.target_names
logger.info(f"Loaded {len(texts_raw)} raw documents across {len(label_names)} categories.")


# ── 2. Clean corpus ───────────────────────────────────────────────────────────
def clean(text: str) -> str:
    """
    Cleaning decisions:
      - Strip lines that look like email artefacts (lines starting with '>' are
        already removed by 'quotes' param, but some slip through).
      - Collapse whitespace: embedding models have a fixed token budget; wasting
        it on blank lines reduces effective context.
      - Lower-case: MiniLM's tokeniser handles case, but consistent casing reduces
        OOV tokens for unusual ALL-CAPS newsgroup conventions.
      - Drop very short posts: fewer than 20 words after cleaning carry little
        semantic content and pollute cluster boundaries.
    """
    # Remove residual email quote lines
    text = re.sub(r"^>.*$", "", text, flags=re.MULTILINE)
    # Remove URLs (add noise without semantic value for our use-case)
    text = re.sub(r"http\S+|www\.\S+", "", text)
    # Remove non-ASCII punctuation / encoding artifacts
    text = re.sub(r"[^\x00-\x7F]+", " ", text)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text.lower()


logger.info("Cleaning corpus...")
docs = []
for text, label_id in zip(texts_raw, labels):
    cleaned = clean(text)
    word_count = len(cleaned.split())
    # Drop documents with < 20 words: too short to carry reliable semantic signal.
    # This removes ~8% of the corpus (mostly empty posts after stripping).
    if word_count < 20:
        continue
    docs.append({
        "text": cleaned[:2000],          # Truncate to 2000 chars; MiniLM has 256-token limit anyway
        "category": label_names[label_id],
        "label_id": int(label_id),
        "word_count": word_count,
    })

logger.info(f"After cleaning: {len(docs)} documents retained.")


# ── 3. Embed ──────────────────────────────────────────────────────────────────
from app.embedder import Embedder
embedder = Embedder()
texts = [d["text"] for d in docs]
vectors = embedder.encode_batch(texts, batch_size=128)
logger.info(f"Embeddings shape: {vectors.shape}")


# ── 4. Fit clustering ─────────────────────────────────────────────────────────
from app.cluster_manager import ClusterManager
cm = ClusterManager()
cm.fit(vectors)

# Assign soft memberships to each document (for metadata storage)
logger.info("Computing soft cluster memberships for all documents...")
memberships = cm.get_membership_batch(vectors)  # (N, 15)
for i, doc in enumerate(docs):
    doc["dominant_cluster"] = int(np.argmax(memberships[i]))
    doc["cluster_dist"] = memberships[i].tolist()  # store as list for pickle compat


# ── 5. Build vector store ─────────────────────────────────────────────────────
from app.vector_store import VectorStore
vs = VectorStore(dim=384)
vs.add(vectors, docs)


# ── 6. Persist ────────────────────────────────────────────────────────────────
vs.save("data/vector_store.pkl")
cm.save("data/cluster_model.pkl")
logger.info("Index build complete. Files written to data/")


# ── 7. Quick sanity-check printout ───────────────────────────────────────────
logger.info("\n=== Cluster summary ===")
import collections
bucket_counts = collections.Counter(d["dominant_cluster"] for d in docs)
for cluster_id in sorted(bucket_counts):
    # Sample 3 representative docs (highest P(cluster|doc))
    cluster_docs = [
        (memberships[i][cluster_id], docs[i])
        for i in range(len(docs))
        if docs[i]["dominant_cluster"] == cluster_id
    ]
    cluster_docs.sort(reverse=True)
    sample_cats = [d["category"] for _, d in cluster_docs[:5]]
    top_cats = collections.Counter(sample_cats).most_common(3)
    logger.info(
        f"  Cluster {cluster_id:2d}: {bucket_counts[cluster_id]:4d} docs  "
        f"top categories: {top_cats}"
    )
