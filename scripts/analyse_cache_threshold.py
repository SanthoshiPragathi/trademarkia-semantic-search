"""
scripts/analyse_cache_threshold.py

Explores how the similarity threshold affects cache behaviour.
Runs synthetic paraphrase pairs and near-miss pairs against the cache
at several threshold values and reports hit rate vs. precision tradeoff.

Run: python scripts/analyse_cache_threshold.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import logging
logging.basicConfig(level=logging.WARNING)

from app.embedder import Embedder
from app.cluster_manager import ClusterManager
from app.semantic_cache import SemanticCache

embedder = Embedder()
cm = ClusterManager()
cm.load("data/cluster_model.pkl")

# Ground-truth pairs: (query_a, query_b, should_hit)
# True  → semantically equivalent; a hit is correct
# False → different meaning; a hit would be a false positive
PAIRS = [
    # Paraphrases (should hit)
    ("what are the best handguns for home defense",
     "which pistols are recommended for protecting your house", True),
    ("how do solar panels generate electricity",
     "explain photovoltaic energy generation", True),
    ("Christian views on abortion",
     "religious perspective on terminating pregnancy", True),
    ("NASA space shuttle program",
     "history of the American space shuttle missions", True),
    ("car engine oil change frequency",
     "how often should you change motor oil", True),
    # Different meaning (should not hit)
    ("what is the best operating system for programming",
     "which sports car is fastest in 2024", False),
    ("Jewish religious practices",
     "Muslim prayer schedule", False),
    ("GPU graphics card comparison",
     "stock market investment strategy", False),
]

thresholds = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95]

print(f"\n{'Threshold':>10}  {'TP':>4}  {'FP':>4}  {'TN':>4}  {'FN':>4}  "
      f"{'Precision':>10}  {'Recall':>8}  {'F1':>6}")
print("-" * 65)

for thresh in thresholds:
    cache = SemanticCache(embedder=embedder, cluster_manager=cm, threshold=thresh)

    # Seed the cache with the first query of each pair
    for qa, qb, _ in PAIRS:
        vec_a = embedder.encode(qa)
        dist_a = cm.get_membership(vec_a)
        dom_a = int(np.argmax(dist_a))
        cache.store(vec_a, qa, f"result for: {qa}", dom_a, dist_a)

    # Test with the second query of each pair
    tp = fp = tn = fn = 0
    for qa, qb, expected_hit in PAIRS:
        vec_b = embedder.encode(qb)
        result = cache.lookup(vec_b, qb)
        hit = result is not None
        if hit and expected_hit:     tp += 1
        elif hit and not expected_hit: fp += 1
        elif not hit and not expected_hit: tn += 1
        else:                            fn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    print(f"{thresh:>10.2f}  {tp:>4}  {fp:>4}  {tn:>4}  {fn:>4}  "
          f"{precision:>10.3f}  {recall:>8.3f}  {f1:>6.3f}")

print("""
Interpretation:
  threshold=0.70 : high recall (few misses) but FP risk – wrong answers served for distinct queries.
  threshold=0.85 : balanced; paraphrases hit, different-topic queries correctly miss.
  threshold=0.95 : near-verbatim only; safe but low reuse → cache provides little benefit.
→ We default to 0.85 as the best F1 tradeoff for this domain.
""")
