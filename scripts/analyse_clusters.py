"""
scripts/analyse_clusters.py

Cluster analysis script to convince a sceptical reader that the GMM clusters
are semantically meaningful.

Outputs:
  1. Per-cluster top categories and representative documents
  2. Boundary documents (high entropy = genuinely uncertain cluster membership)
  3. Cosine similarity distribution within vs. across clusters
  4. BIC/AIC chart (justifying k=15)

Run: python scripts/analyse_clusters.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pickle
import collections
import logging
from scipy.stats import entropy as shannon_entropy

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# ── Load artefacts ────────────────────────────────────────────────────────────
logger.info("Loading vector store and cluster model...")
from app.vector_store import VectorStore
from app.cluster_manager import ClusterManager

vs = VectorStore()
vs.load("data/vector_store.pkl")
cm = ClusterManager()
cm.load("data/cluster_model.pkl")

docs = vs.documents
n_docs = len(docs)
n_clusters = cm.n_clusters
logger.info(f"Loaded {n_docs} documents, {n_clusters} clusters.")

memberships = np.array([d["cluster_dist"] for d in docs])  # (N, 15)
dominant = np.array([d["dominant_cluster"] for d in docs])


# ── 1. Per-cluster semantics ──────────────────────────────────────────────────
print("\n" + "="*70)
print("CLUSTER SEMANTICS (dominant category mix + representative snippet)")
print("="*70)

for cid in range(n_clusters):
    mask = dominant == cid
    cluster_docs = [docs[i] for i in range(n_docs) if mask[i]]
    if not cluster_docs:
        continue

    # Category distribution
    cat_counts = collections.Counter(d["category"] for d in cluster_docs)
    top_cats = cat_counts.most_common(4)

    # Representative: highest P(cid | doc)
    probs_in_cluster = memberships[mask, cid]
    rep_idx_local = np.argmax(probs_in_cluster)
    rep_doc = cluster_docs[rep_idx_local]
    snippet = rep_doc["text"][:200].replace("\n", " ")

    # Purity: fraction belonging to the single dominant category
    purity = top_cats[0][1] / len(cluster_docs) if cluster_docs else 0

    print(f"\nCluster {cid:2d}  ({len(cluster_docs)} docs, purity={purity:.2f})")
    print(f"  Top categories: {top_cats}")
    print(f"  Representative snippet: '{snippet}...'")


# ── 2. Boundary documents (high entropy = multi-cluster membership) ───────────
print("\n" + "="*70)
print("BOUNDARY DOCUMENTS (most uncertain cluster assignments)")
print("="*70)

entropies = np.array([shannon_entropy(memberships[i]) for i in range(n_docs)])
# Higher entropy → more uniformly distributed across clusters → boundary doc
top_boundary_indices = np.argsort(entropies)[::-1][:10]

for rank, idx in enumerate(top_boundary_indices):
    doc = docs[idx]
    membership_str = ", ".join(
        f"C{i}:{memberships[idx][i]:.2f}"
        for i in np.argsort(memberships[idx])[::-1][:3]
    )
    snippet = doc["text"][:150].replace("\n", " ")
    print(f"\n[{rank+1}] entropy={entropies[idx]:.3f}  category={doc['category']}")
    print(f"      top memberships: {membership_str}")
    print(f"      snippet: '{snippet}...'")


# ── 3. BIC analysis (k selection justification) ───────────────────────────────
print("\n" + "="*70)
print("BIC / AIC ANALYSIS  (justifying k=15)")
print("="*70)

# We already fit the final model; show the stored BIC if available, else re-compute
# for a small range to demonstrate the elbow.
try:
    from sklearn.mixture import GaussianMixture
    from sklearn.decomposition import PCA

    # Re-use the already-fitted PCA from cluster manager
    # We load raw vectors via FAISS reconstruction
    n_sample = min(5000, n_docs)
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(n_docs, n_sample, replace=False)

    import faiss
    sample_vecs = np.zeros((n_sample, 384), dtype=np.float32)
    vs.index.reconstruct_batch(sample_idx.tolist(), sample_vecs)
    reduced = cm.pca.transform(sample_vecs)

    ks = [5, 8, 10, 12, 15, 18, 20, 25]
    bics, aics = [], []
    for k in ks:
        gm = GaussianMixture(n_components=k, covariance_type="full",
                              max_iter=100, random_state=42)
        gm.fit(reduced)
        bics.append(gm.bic(reduced))
        aics.append(gm.aic(reduced))
        print(f"  k={k:2d}  BIC={gm.bic(reduced):,.0f}  AIC={gm.aic(reduced):,.0f}")

    best_bic_k = ks[np.argmin(bics)]
    print(f"\n  Best k by BIC: {best_bic_k}  (our choice: {n_clusters})")
except Exception as e:
    logger.warning(f"BIC analysis skipped: {e}")


# ── 4. Within-cluster vs cross-cluster similarity ────────────────────────────
print("\n" + "="*70)
print("INTRA vs INTER CLUSTER COSINE SIMILARITY")
print("="*70)

n_pairs = 2000
rng = np.random.default_rng(0)
intra_sims, inter_sims = [], []

for _ in range(n_pairs):
    # Intra: two docs from the same cluster
    cid = rng.integers(0, n_clusters)
    idxs = np.where(dominant == cid)[0]
    if len(idxs) < 2:
        continue
    i, j = rng.choice(idxs, 2, replace=False)
    vi = np.zeros(384, dtype=np.float32)
    vj = np.zeros(384, dtype=np.float32)
    vs.index.reconstruct(int(i), vi)
    vs.index.reconstruct(int(j), vj)
    intra_sims.append(float(np.dot(vi, vj)))

for _ in range(n_pairs):
    # Inter: two docs from different clusters
    c1, c2 = rng.choice(n_clusters, 2, replace=False)
    idx1 = rng.choice(np.where(dominant == c1)[0])
    idx2 = rng.choice(np.where(dominant == c2)[0])
    vi = np.zeros(384, dtype=np.float32)
    vj = np.zeros(384, dtype=np.float32)
    vs.index.reconstruct(int(idx1), vi)
    vs.index.reconstruct(int(idx2), vj)
    inter_sims.append(float(np.dot(vi, vj)))

print(f"  Intra-cluster cosine: mean={np.mean(intra_sims):.3f}  std={np.std(intra_sims):.3f}")
print(f"  Inter-cluster cosine: mean={np.mean(inter_sims):.3f}  std={np.std(inter_sims):.3f}")
print(f"  Separation (delta mean): {np.mean(intra_sims) - np.mean(inter_sims):.3f}")
print("\nAnalysis complete.")
