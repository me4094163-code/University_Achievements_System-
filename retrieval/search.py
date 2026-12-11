
    
  
"""Hybrid retrieval for University Achievements RAG (Semantic + BM25 + RRF)."""
from __future__ import annotations
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from indexing.embedder import ARTIFACTS_DIR, EMBED_MODEL, load_model
from retrieval.router import detect_university
from retrieval.text import normalize_arabic
from retrieval.university_filter import belongs_to_university

def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", normalize_arabic(text))


@lru_cache(maxsize=256)
def _embed_query(query: str) -> np.ndarray:
    """Embed one query (cached, so searching both universities embeds it once)."""
    model = load_model(EMBED_MODEL)
    vector = model.encode([query], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(vector[0], dtype=np.float32)


def warmup() -> None:
    """Load both indexes and the embedding model so the first request is fast."""
    for uni in ("svu", "svnu"):
        _load_index(uni)
    _embed_query("warmup")


def index_status() -> dict[str, Any]:
    status: dict[str, Any] = {}
    for uni in ("svu", "svnu"):
        try:
            status[uni] = len(_load_index(uni)[0])
        except Exception as exc:  # reported by /health, never raised
            status[uni] = f"error: {exc}"
    return status


@lru_cache(maxsize=2)
def _load_index(university: str) -> tuple[list[dict[str, Any]], np.ndarray, BM25Okapi]:
    uni = university.lower()
    if uni not in {"svu", "svnu"}:
        raise ValueError("university must be 'svu' or 'svnu'")

    index_dir = ARTIFACTS_DIR / uni
    required = [index_dir / "chunks.json", index_dir / "embeddings.npy", index_dir / "bm25_index.json", index_dir / "manifest.json"]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Index artifacts are missing. Build them first with: python -m indexing.build_index. Missing: "
            + ", ".join(missing)
        )

    chunks = json.loads(required[0].read_text(encoding="utf-8"))
    vectors = np.load(required[1]).astype(np.float32)
    bm25_data = json.loads(required[2].read_text(encoding="utf-8"))
    corpus = bm25_data.get("tokenized_corpus", [])

    if len(chunks) != len(vectors) or len(chunks) != len(corpus):
        raise ValueError(f"Index files are inconsistent for {uni}: chunks={len(chunks)}, embeddings={len(vectors)}, bm25={len(corpus)}")
    if not chunks:
        raise ValueError(f"The {uni} index is empty")

    return chunks, vectors, BM25Okapi(corpus)


def hybrid_search(
    query: str,
    university: str = "svu",
    top_k: int = 5,
    candidate_k: int = 30,
    rrf_k: int = 60,
) -> list[dict[str, Any]]:
    """Return top chunks ranked by Reciprocal Rank Fusion of semantic and BM25 results."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if top_k < 1 or candidate_k < 1:
        raise ValueError("top_k and candidate_k must be positive")

    uni = university.lower()
    chunks, doc_vectors, bm25 = _load_index(uni)
    query_vector = _embed_query(query.strip())
    semantic_scores = doc_vectors @ query_vector
    semantic_order = np.argsort(-semantic_scores)[: min(candidate_k, len(chunks))]

    bm25_scores = np.asarray(bm25.get_scores(tokenize(query)), dtype=np.float32)
    bm25_order = np.argsort(-bm25_scores)[: min(candidate_k, len(chunks))]

    # Reciprocal Rank Fusion avoids mixing incomparable cosine and BM25 score scales.
    fused: dict[int, float] = {}
    for rank, idx in enumerate(semantic_order, start=1):
        fused[int(idx)] = fused.get(int(idx), 0.0) + 1.0 / (rrf_k + rank)
    for rank, idx in enumerate(bm25_order, start=1):
        fused[int(idx)] = fused.get(int(idx), 0.0) + 1.0 / (rrf_k + rank)

    # ترتيب النتائج المدمجة ثم الاحتفاظ بقطع الجامعة المطلوبة فقط.
    ranked = sorted(fused, key=fused.get, reverse=True)
    filtered = [idx for idx in ranked if belongs_to_university(chunks[idx], uni)]
    ranked = filtered[:top_k]

    results: list[dict[str, Any]] = []
    for idx in ranked:
        item = dict(chunks[idx])
        item["retrieval_score"] = round(float(fused[idx]), 6)
        item["semantic_score"] = round(float(semantic_scores[idx]), 6)
        item["bm25_score"] = round(float(bm25_scores[idx]), 6)
        results.append(item)
    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="University-aware Hybrid Search"
    )

    parser.add_argument(
        "query",
        help="Question or search query"
    )

    parser.add_argument(
        "--university",
        choices=["svu", "svnu", "auto"],
        default="auto"
    )

    parser.add_argument("--top-k", type=int, default=5)

    args = parser.parse_args()

    university = (
        detect_university(args.query)
        if args.university == "auto"
        else args.university
    )

    print(f"\nSelected University: {university.upper()}\n")

    results = hybrid_search(
        query=args.query,
        university=university,
        top_k=args.top_k
    )

    for number, result in enumerate(results, start=1):
        print(
            f"\n[{number}] {result.get('title', '')} "
            f"| {result.get('university', '')} "
            f"| score={result['retrieval_score']}"
        )

        print(result.get("text", ""))
        print("Source:", result.get("source_url", ""))
