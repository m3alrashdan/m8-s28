"""Measure hybrid baseline vs. cross-encoder rerank on the labeled set."""

from __future__ import annotations

import json
import os
import time

import weaviate
from sentence_transformers import SentenceTransformer

from rerank import _fetch_candidate_texts, cross_encoder_rerank
from retrieval_helpers import hybrid_search, index_corpus_if_needed

WEAVIATE_URL = os.getenv("WEAVIATE_URL", "http://localhost:8080")
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
CORPUS_PATH = os.path.join(DATA_DIR, "corpus.jsonl")
EVAL_PATH = os.path.join(DATA_DIR, "retrieval_eval.jsonl")


def _load_eval_rows() -> list[dict[str, str]]:
    with open(EVAL_PATH) as f:
        return [json.loads(line) for line in f]


def _metrics(rankings: list[list[str]], gold_ids: list[str], k: int = 5) -> tuple[float, float]:
    hits = 0
    reciprocal_ranks = []
    for ranking, gold_id in zip(rankings, gold_ids):
        top_k = ranking[:k]
        hits += int(gold_id in top_k)
        try:
            reciprocal_ranks.append(1.0 / (ranking.index(gold_id) + 1))
        except ValueError:
            reciprocal_ranks.append(0.0)

    return hits / len(gold_ids), sum(reciprocal_ranks) / len(reciprocal_ranks)


def main() -> None:
    client = weaviate.Client(WEAVIATE_URL)
    if not client.is_ready():
        raise SystemExit(f"Weaviate not reachable at {WEAVIATE_URL}")

    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    index_corpus_if_needed(client, CORPUS_PATH, embedder)
    rows = _load_eval_rows()

    # Warm model caches outside the timed loop.
    cross_encoder_rerank(
        "warm up",
        [{"doc_id": "warmup", "text": "warm up passage for cross encoder"}],
        k_out=1,
    )

    hybrid_rankings: list[list[str]] = []
    rerank_rankings: list[list[str]] = []
    hybrid_latencies: list[float] = []
    rerank_latencies: list[float] = []
    total_latencies: list[float] = []

    for row in rows:
        query = row["query"]

        started = time.perf_counter()
        candidate_ids = hybrid_search(client, query, 50, embedder, alpha=0.5)
        hybrid_done = time.perf_counter()
        candidates = _fetch_candidate_texts(client, candidate_ids)
        reranked_ids = cross_encoder_rerank(query, candidates, k_out=5)
        done = time.perf_counter()

        hybrid_rankings.append(candidate_ids[:5])
        rerank_rankings.append(reranked_ids)
        hybrid_latencies.append((hybrid_done - started) * 1000)
        rerank_latencies.append((done - hybrid_done) * 1000)
        total_latencies.append((done - started) * 1000)

    gold_ids = [row["gold_doc_id"] for row in rows]
    hybrid_recall, hybrid_mrr = _metrics(hybrid_rankings, gold_ids)
    rerank_recall, rerank_mrr = _metrics(rerank_rankings, gold_ids)

    print(f"queries: {len(rows)}")
    print(f"hybrid recall@5: {hybrid_recall:.3f}")
    print(f"hybrid MRR: {hybrid_mrr:.3f}")
    print(f"rerank recall@5: {rerank_recall:.3f}")
    print(f"rerank MRR: {rerank_mrr:.3f}")
    print(f"hybrid latency ms/query: {sum(hybrid_latencies) / len(hybrid_latencies):.1f}")
    print(f"rerank latency ms/query: {sum(rerank_latencies) / len(rerank_latencies):.1f}")
    print(f"total latency ms/query: {sum(total_latencies) / len(total_latencies):.1f}")

    improved = []
    regressed = []
    for row, hybrid_ids, rerank_ids in zip(rows, hybrid_rankings, rerank_rankings):
        hybrid_hit = row["gold_doc_id"] in hybrid_ids[:5]
        rerank_hit = row["gold_doc_id"] in rerank_ids[:5]
        if rerank_hit and not hybrid_hit:
            improved.append(row["query"])
        elif hybrid_hit and not rerank_hit:
            regressed.append(row["query"])

    print(f"improved queries: {len(improved)}")
    for query in improved[:5]:
        print(f"  + {query}")
    print(f"regressed queries: {len(regressed)}")
    for query in regressed[:5]:
        print(f"  - {query}")


if __name__ == "__main__":
    main()
