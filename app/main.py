"""
Trademarkia AI/ML Engineer Task - FastAPI Semantic Search Service
Author: Candidate Submission

This module implements a FastAPI service exposing:
  - POST /query        : semantic search with cache lookup
  - GET  /cache/stats  : cache statistics
  - DELETE /cache      : flush cache and reset stats
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import time
import logging

from app.embedder import Embedder
from app.vector_store import VectorStore
from app.semantic_cache import SemanticCache
from app.cluster_manager import ClusterManager

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Trademarkia Semantic Search API",
    description="Semantic search over 20 Newsgroups with fuzzy clustering and semantic cache",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Global state (loaded once at startup) ────────────────────────────────────
embedder: Embedder = None
vector_store: VectorStore = None
cache: SemanticCache = None
cluster_manager: ClusterManager = None


@app.on_event("startup")
async def startup_event():
    global embedder, vector_store, cache, cluster_manager
    logger.info("Loading components...")
    embedder = Embedder()
    vector_store = VectorStore()
    cluster_manager = ClusterManager()
    cache = SemanticCache(embedder=embedder, cluster_manager=cluster_manager, threshold=0.85)

    # Load pre-built index if available, otherwise build it
    import os
    if os.path.exists("data/vector_store.pkl.faiss"):
        logger.info("Loading existing vector store...")
        vector_store.load("data/vector_store.pkl")
        cluster_manager.load("data/cluster_model.pkl")
    else:
        logger.info("No pre-built index found. Run scripts/build_index.py first.")
    logger.info("Startup complete.")


# ── Request / Response Models ─────────────────────────────────────────────────
class QueryRequest(BaseModel):
    query: str


class QueryResponse(BaseModel):
    query: str
    cache_hit: bool
    matched_query: str | None
    similarity_score: float | None
    result: str
    dominant_cluster: int


# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.post("/query", response_model=QueryResponse)
async def query_endpoint(req: QueryRequest):
    """
    Embed the query, check semantic cache, return results.
    On cache miss: retrieve from vector store, store in cache, return.
    """
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query must not be empty.")

    query_vec = embedder.encode(req.query)

    # 1. Check semantic cache
    cached = cache.lookup(query_vec, req.query)
    if cached is not None:
        return QueryResponse(
            query=req.query,
            cache_hit=True,
            matched_query=cached["matched_query"],
            similarity_score=round(cached["similarity_score"], 4),
            result=cached["result"],
            dominant_cluster=cached["dominant_cluster"],
        )

    # 2. Cache miss → retrieve from vector store
    results = vector_store.search(query_vec, top_k=5)
    if not results:
        result_text = "No relevant documents found."
        dominant_cluster = -1
    else:
        # Build a short summary from top results
        snippets = [r["text"][:300] for r in results[:3]]
        result_text = "\n---\n".join(snippets)
        dominant_cluster = int(results[0].get("dominant_cluster", 0))

    # 3. Get cluster membership for query
    cluster_dist = cluster_manager.get_membership(query_vec)
    dominant_cluster = int(np.argmax(cluster_dist))

    # 4. Store in cache
    cache.store(
        query_vec=query_vec,
        query_text=req.query,
        result=result_text,
        dominant_cluster=dominant_cluster,
        cluster_dist=cluster_dist,
    )

    return QueryResponse(
        query=req.query,
        cache_hit=False,
        matched_query=None,
        similarity_score=None,
        result=result_text,
        dominant_cluster=dominant_cluster,
    )


@app.get("/cache/stats")
async def cache_stats():
    """Return current cache statistics."""
    stats = cache.stats()
    return {
        "total_entries": stats["total_entries"],
        "hit_count": stats["hit_count"],
        "miss_count": stats["miss_count"],
        "hit_rate": round(stats["hit_rate"], 4),
    }


@app.delete("/cache")
async def flush_cache():
    """Flush the cache and reset all statistics."""
    cache.flush()
    return {"message": "Cache flushed and stats reset."}


@app.get("/health")
async def health():
    return {"status": "ok", "entries_in_cache": cache.stats()["total_entries"]}
