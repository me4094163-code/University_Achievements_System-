"""Optional cross-encoder reranking for hybrid retrieval candidates."""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

from indexing.device import resolve_device


@lru_cache(maxsize=1)
def _load_reranker(model_name: str, device: str):
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name, device=device)


def rerank(query: str, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rank candidates by query/document relevance using a multilingual cross-encoder."""
    if not results:
        return []

    model_name = os.environ.get("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
    device = resolve_device(os.environ.get("RERANKER_DEVICE"))
    model = _load_reranker(model_name, device)
    pairs = [(query, item.get("text", "")) for item in results]
    scores = model.predict(pairs, show_progress_bar=False)

    reranked = []
    for item, score in zip(results, scores):
        ranked_item = dict(item)
        ranked_item["reranker_score"] = round(float(score), 6)
        reranked.append(ranked_item)
    return sorted(reranked, key=lambda item: item["reranker_score"], reverse=True)
