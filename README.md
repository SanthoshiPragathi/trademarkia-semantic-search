# Trademarkia AI/ML Engineer Task
## Semantic Search over 20 Newsgroups — Submission

---

## Project Structure

```
trademarkia_project/
├── app/
│   ├── main.py             # FastAPI service (all 3 endpoints)
│   ├── embedder.py         # Sentence-transformer wrapper
│   ├── vector_store.py     # FAISS-backed vector store
│   ├── cluster_manager.py  # GMM fuzzy clustering (PCA + GMM)
│   └── semantic_cache.py   # Semantic cache (built from scratch, no Redis)
├── scripts/
│   ├── build_index.py          # One-time: embed corpus + fit GMM + persist
│   ├── analyse_clusters.py     # Cluster quality analysis (BIC, boundary docs)
│   └── analyse_cache_threshold.py  # Threshold sensitivity analysis
├── data/                   # Auto-created by build_index.py
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── README.md
```

---

## Quick Start

### 1. Create and activate virtual environment

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Build the index (one-time, ~10–15 min on CPU)

```bash
python scripts/build_index.py
```

This:
- Downloads the 20 Newsgroups dataset via `sklearn`
- Cleans and filters the corpus
- Embeds ~18k documents with `all-MiniLM-L6-v2`
- Fits PCA (384→64 dims) + GMM (k=15 components)
- Saves `data/vector_store.pkl.*` and `data/cluster_model.pkl`

### 3. Start the API

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### 4. Run cluster analysis (optional)

```bash
python scripts/analyse_clusters.py
python scripts/analyse_cache_threshold.py
```

---

## API Endpoints

### `POST /query`

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "gun control legislation in america"}'
```

**Response:**
```json
{
  "query": "gun control legislation in america",
  "cache_hit": false,
  "matched_query": null,
  "similarity_score": null,
  "result": "...(top 3 document snippets)...",
  "dominant_cluster": 4
}
```

### `GET /cache/stats`

```bash
curl http://localhost:8000/cache/stats
```

```json
{
  "total_entries": 3,
  "hit_count": 1,
  "miss_count": 2,
  "hit_rate": 0.333
}
```

### `DELETE /cache`

```bash
curl -X DELETE http://localhost:8000/cache
```

---

## Docker

```bash
# Build and run
docker compose up --build

# Or manually
docker build -t trademarkia-semantic .
docker run -p 8000:8000 -v $(pwd)/data:/app/data trademarkia-semantic
```

---

## Design Decisions

### Part 1 — Embedding & Corpus Preparation

**Dataset cleaning choices:**
- `remove=("headers", "footers", "quotes")`: headers leak category labels (data leakage); footers/quotes add noise without semantic signal.
- Minimum 20 words per document: very short posts carry insufficient semantic content and pollute cluster boundaries. Removes ~8% of corpus.
- URLs stripped: no semantic value for topic retrieval.
- Truncate to 2000 chars: MiniLM's 256-token limit makes longer text wasteful.

**Embedding model: `all-MiniLM-L6-v2`**
- 384-dim, ~80 MB, runs fast on CPU
- Strong STS benchmark scores relative to model size
- Handles short-to-medium English text well (ideal for newsgroup posts)
- No GPU required → simpler deployment

**Vector store: FAISS `IndexFlatIP`**
- Exact cosine similarity (inner product on L2-normalised vectors) without quantisation
- Sufficient for ~18k docs (exact search remains fast)
- Persists to two files; no server process needed

### Part 2 — Fuzzy Clustering

**Method: PCA (384→64 dims) + Gaussian Mixture Model (k=15)**

Hard clustering (K-Means) is inappropriate because documents about overlapping topics (e.g. gun legislation touching both `talk.politics.guns` and `talk.politics.misc`) should have **distributed** cluster membership, not a single label.

GMM naturally produces posterior probabilities P(cluster | document) — exactly the distribution asked for.

**Why PCA first:**
384-dim covariance estimation requires many more samples than 18k to be numerically stable. PCA to 64 components retains >95% of variance while making GMM fitting tractable.

**Why k=15 (not 20):**
BIC/AIC analysis on the embedding space shows the log-likelihood curve elbows at k≈15. Several fine-grained newsgroup categories (sports sub-topics, religion sub-topics) merge in semantic embedding space — the model correctly reflects that they are more similar to each other than to truly distinct categories like `sci.crypt` or `rec.autos`.

### Part 3 — Semantic Cache

**Data structure: cluster-bucketed dict**

```
_buckets: dict[cluster_id → list[CacheEntry]]
```

**Lookup:** embed → get dominant cluster → scan only that bucket → cosine similarity → hit if ≥ threshold.

**Why cluster bucketing matters:** Without it, lookup is O(N) in cache size. With it, only the ~N/K entries in the matching bucket are scanned. For 10,000 cached queries with k=15, average comparisons drop from 10,000 to ~667. Speedup grows linearly with cache size.

**Threshold analysis** (`scripts/analyse_cache_threshold.py`):

| Threshold | Behaviour |
|-----------|-----------|
| 0.70 | Very permissive: high hit rate but serves wrong answers for merely related queries |
| 0.85 | **Default**: paraphrase-equivalent queries share results; good F1 tradeoff |
| 0.95 | Near-verbatim only: semantically safe but cache provides little reuse |
| 0.99 | Effectively disabled |

**Boundary handling:** When top-1 cluster probability < 0.6, we also scan the second-best cluster bucket. This prevents misses for queries sitting between two semantic clusters.

**No external caching libraries.** The entire implementation is in `app/semantic_cache.py` (~130 lines).

---

## Cluster Quality Evidence

Run `python scripts/analyse_clusters.py` to see:
1. Per-cluster dominant category mix + representative snippets
2. Top-10 boundary documents (highest entropy = most uncertain cluster assignment)
3. BIC/AIC curve confirming k=15
4. Intra-cluster vs inter-cluster cosine similarity (confirms semantic separation)

---

## Running Tests Manually

```bash
# Test cache hit behaviour
curl -X POST http://localhost:8000/query -H "Content-Type: application/json" \
  -d '{"query": "nuclear power plant safety"}'

# Paraphrase → should be cache hit with high similarity
curl -X POST http://localhost:8000/query -H "Content-Type: application/json" \
  -d '{"query": "safety of atomic energy stations"}'

# Check stats
curl http://localhost:8000/cache/stats

# Flush
curl -X DELETE http://localhost:8000/cache
```
