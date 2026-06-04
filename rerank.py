"""Module 8 — Thursday Stretch (Honors Track): Cross-Encoder Re-Ranking.

Add a cross-encoder re-ranking stage to the lab's hybrid retriever and
evaluate the cost/benefit. Cross-encoders score (query, passage) pairs
jointly rather than independently — they produce a more discriminative
ranking, but at a real latency cost.

Use cross-encoder/ms-marco-MiniLM-L-6-v2 from sentence-transformers.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import weaviate

from retrieval_helpers import CLASS_NAME, hybrid_search

CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@lru_cache(maxsize=1)
def _cross_encoder():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(CROSS_ENCODER_MODEL)


def _candidate_doc_id(candidate: dict[str, Any]) -> str:
    doc_id = candidate.get("doc_id", candidate.get("id"))
    if doc_id is None:
        raise KeyError("candidate must include 'doc_id' or 'id'")
    return str(doc_id)


def cross_encoder_rerank(query: str, candidates: list[dict], k_out: int = 5) -> list[str]:
    """Re-rank a candidate list using a cross-encoder.

    `candidates` is a list of {"doc_id": str, "text": str} (or a similar
    schema providing the text to score). Score each (query, candidate.text)
    pair; sort descending; return the top-`k_out` doc_id strings.

    Hint:
        from sentence_transformers import CrossEncoder
        ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        pairs = [(query, c["text"]) for c in candidates]
        scores = ce.predict(pairs)
        # argsort descending, take top k_out, map back to doc_id
    """
    if k_out <= 0 or not candidates:
        return []

    pairs = [(query, str(candidate["text"])) for candidate in candidates]
    scores = _cross_encoder().predict(pairs)
    ranked = sorted(
        zip(candidates, scores),
        key=lambda item: float(item[1]),
        reverse=True,
    )

    return [_candidate_doc_id(candidate) for candidate, _ in ranked[:k_out]]


def _fetch_candidate_texts(client: weaviate.Client, doc_ids: list[str]) -> list[dict[str, str]]:
    if not doc_ids:
        return []

    response = (
        client.query.get(CLASS_NAME, ["doc_id", "text"])
        .with_where(
            {
                "path": ["doc_id"],
                "operator": "ContainsAny",
                "valueTextArray": doc_ids,
            }
        )
        .with_limit(len(doc_ids))
        .do()
    )
    items = response.get("data", {}).get("Get", {}).get(CLASS_NAME, []) or []
    by_id = {item["doc_id"]: item["text"] for item in items if "doc_id" in item and "text" in item}

    return [{"doc_id": doc_id, "text": by_id[doc_id]} for doc_id in doc_ids if doc_id in by_id]


def rerank_search(
    client: weaviate.Client,
    query: str,
    embedder,
    k_in: int = 50,
    k_out: int = 5,
) -> list[str]:
    """Two-stage retriever: hybrid retrieve k_in, cross-encoder re-rank to k_out.

    Stage 1: hybrid_search(client, query, k_in, embedder, alpha=0.5) -> list[doc_id]
    Stage 2: resolve each doc_id back to its text from Weaviate
    Stage 3: cross_encoder_rerank(query, candidates, k_out)

    Return the ordered list of doc_id strings, length <= k_out.
    """
    candidate_ids = hybrid_search(client, query, k_in, embedder, alpha=0.5)
    candidates = _fetch_candidate_texts(client, candidate_ids)
    return cross_encoder_rerank(query, candidates, k_out)
