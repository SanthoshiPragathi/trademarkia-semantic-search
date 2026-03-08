"""
app/semantic_cache.py

A semantic cache built from first principles – no Redis, Memcached, or caching libs.

Design overview
───────────────
Traditional caches key on exact string equality.  Two queries that mean the same
thing but are phrased differently ("gun control laws" vs "firearms legislation")
produce two misses even though the answer is identical.  We fix this by keying on
*embedding similarity* rather than string equality.

Data structure
──────────────
The cache is a dict of buckets keyed by *dominant cluster id*:

    _buckets: dict[int, list[CacheEntry]]

Each CacheEntry stores:
  - query_text  : original string
  - query_vec   : embedding (384-d float32 numpy array)
  - result      : the document snippets returned for this query
  - dominant_cluster : int
  - cluster_dist : soft membership vector (N_CLUSTERS,)
  - timestamp   : for potential LRU eviction (not enforced here but cheap to add)

Lookup algorithm (O(B) where B = avg bucket size, typically << N_total)
  1. Compute dominant cluster of incoming query.
  2. Retrieve only the bucket for that cluster.
  3. For each entry in the bucket compute cosine similarity
     (dot product of L2-normalised vectors → fast numpy).
  4. If max similarity ≥ threshold → cache hit; return stored result.
  5. Otherwise → miss; caller computes result and calls store().

Why cluster-bucketing matters
──────────────────────────────
Without bucketing, lookup is O(N) in the total number of cached queries.
With bucketing, only the ~N/K entries in the matching bucket are scanned, where K
is the number of clusters (15 in our setup).  For 10,000 cached queries this
reduces average comparisons from 10,000 to ~667.  The speedup grows linearly with
cache size – exactly when you need it most.

Note: a query sitting on a cluster boundary (high probability for two clusters)
could miss its nearest cached neighbour if that neighbour lives in the other bucket.
We mitigate this by also checking the second-highest-probability bucket when the
top-1 probability is below 0.6.  This costs at most one extra bucket scan.

Threshold parameter  ← the tunable decision the spec asks about
────────────────────
threshold ∈ (0, 1) controls what counts as a "hit".

  threshold = 0.70 → permissive.  Semantically related but distinct queries share
                     results.  Hit rate is high but recall precision is low – users
                     may get answers to a slightly different question.

  threshold = 0.85 → balanced (our default).  Essentially paraphrase-equivalent
                     queries share results.  Good hit rate in practice for the
                     newsgroups domain without sacrificing answer relevance.

  threshold = 0.95 → strict.  Near-verbatim rewrites are the only hits.  Behaves
                     almost like an exact-string cache; hit rate collapses but
                     every hit is semantically correct.

  threshold = 0.99 → effectively disabled.  Every query is a miss.

We expose this as a constructor argument so operators can tune it per deployment.
"""

import numpy as np
import time
import threading
from dataclasses import dataclass, field
from typing import Optional
import logging

logger = logging.getLogger(__name__)


@dataclass
class CacheEntry:
    query_text: str
    query_vec: np.ndarray          # (384,) float32, L2-normalised
    result: str
    dominant_cluster: int
    cluster_dist: np.ndarray       # (N_CLUSTERS,) float32
    timestamp: float = field(default_factory=time.time)


class SemanticCache:
    """
    Thread-safe semantic cache backed by cluster-bucketed cosine similarity search.
    """

    def __init__(self, embedder, cluster_manager, threshold: float = 0.85):
        """
        Args:
            embedder       : Embedder instance (used only if we later re-encode)
            cluster_manager: ClusterManager instance for bucket assignment
            threshold      : cosine-similarity threshold for a cache hit [0, 1]
        """
        self.embedder = embedder
        self.cluster_manager = cluster_manager
        self.threshold = threshold

        # Core storage: cluster_id → list of CacheEntry
        self._buckets: dict[int, list[CacheEntry]] = {}
        self._lock = threading.Lock()

        # Stats
        self._hit_count = 0
        self._miss_count = 0

    # ── Lookup ────────────────────────────────────────────────────────────────
    def lookup(self, query_vec: np.ndarray, query_text: str) -> Optional[dict]:
        """
        Check whether a semantically equivalent query is already cached.

        Returns a dict with cached data on hit, or None on miss.
        Updates hit/miss counters.
        """
        cluster_dist = self.cluster_manager.get_membership(query_vec)
        top_clusters = self._get_candidate_clusters(cluster_dist)

        with self._lock:
            best_score = -1.0
            best_entry: Optional[CacheEntry] = None

            for cluster_id in top_clusters:
                bucket = self._buckets.get(cluster_id, [])
                for entry in bucket:
                    # Cosine similarity: dot of two L2-normalised vectors
                    score = float(np.dot(query_vec, entry.query_vec))
                    if score > best_score:
                        best_score = score
                        best_entry = entry

            if best_entry is not None and best_score >= self.threshold:
                self._hit_count += 1
                logger.info(
                    f"Cache HIT  sim={best_score:.4f} "
                    f"cluster={best_entry.dominant_cluster} "
                    f"matched='{best_entry.query_text[:60]}'"
                )
                return {
                    "matched_query": best_entry.query_text,
                    "similarity_score": best_score,
                    "result": best_entry.result,
                    "dominant_cluster": best_entry.dominant_cluster,
                }

            self._miss_count += 1
            logger.info(f"Cache MISS  best_sim={best_score:.4f}")
            return None

    # ── Store ─────────────────────────────────────────────────────────────────
    def store(
        self,
        query_vec: np.ndarray,
        query_text: str,
        result: str,
        dominant_cluster: int,
        cluster_dist: np.ndarray,
    ) -> None:
        entry = CacheEntry(
            query_text=query_text,
            query_vec=query_vec.copy(),
            result=result,
            dominant_cluster=dominant_cluster,
            cluster_dist=cluster_dist.copy(),
        )
        with self._lock:
            self._buckets.setdefault(dominant_cluster, []).append(entry)
        logger.info(
            f"Cache STORE cluster={dominant_cluster} "
            f"total={self._total_entries()} '{query_text[:60]}'"
        )

    # ── Stats & management ────────────────────────────────────────────────────
    def stats(self) -> dict:
        total = self._total_entries()
        total_requests = self._hit_count + self._miss_count
        hit_rate = self._hit_count / total_requests if total_requests > 0 else 0.0
        return {
            "total_entries": total,
            "hit_count": self._hit_count,
            "miss_count": self._miss_count,
            "hit_rate": hit_rate,
        }

    def flush(self) -> None:
        with self._lock:
            self._buckets.clear()
            self._hit_count = 0
            self._miss_count = 0
        logger.info("Cache flushed.")

    # ── Internal helpers ──────────────────────────────────────────────────────
    def _get_candidate_clusters(self, cluster_dist: np.ndarray) -> list[int]:
        """
        Return cluster ids to scan.  Always includes the top-1 cluster.
        Also includes top-2 when the top-1 probability is ambiguous (< 0.6),
        covering queries that sit on cluster boundaries.
        """
        sorted_ids = np.argsort(cluster_dist)[::-1]
        candidates = [int(sorted_ids[0])]
        if len(sorted_ids) > 1 and float(cluster_dist[sorted_ids[0]]) < 0.6:
            candidates.append(int(sorted_ids[1]))
        return candidates

    def _total_entries(self) -> int:
        return sum(len(v) for v in self._buckets.values())
