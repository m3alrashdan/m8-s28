# Rerank Report - Module 8 Thursday Stretch

## Setup

- Hybrid `k_in`: 50
- Re-ranked `k_out`: 5
- Cross-encoder model: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- Hardware: AMD Ryzen 7 5800H, 22 GiB RAM, Ubuntu 24.04/Linux 6.17, CPU only
- Eval set: 60 labeled queries from `data/retrieval_eval.jsonl`

## Metrics

| Pipeline | recall@5 | MRR | per-query latency |
|---|---:|---:|---:|
| Hybrid baseline | 0.850 | 0.664 | 22.5 ms |
| Hybrid + cross-encoder rerank | 0.783 | 0.623 | 2669.5 ms |

The rerank pipeline split was 22.5 ms/query for hybrid retrieval and 2647.0
ms/query for resolving/scoring the 50 cross-encoder pairs. The measured
overhead was therefore about 2.65 seconds/query, or roughly 118x the baseline
hybrid latency.

## Cost/Benefit

On this run, re-ranking did not pay off as a default retrieval stage. It fixed
two misses: "Turn away a bug if no reproducible test case exists?" and "Should
organizations penalize developers for the amount of defect reports filed against
code they worked on?" However, it introduced six new misses, including "Does
having a dynamic URL for all pages in my blog put me at disadvantage SEO wise?",
"Adding http:// in internal links", and "Android Jelly Bean: fix search button".
The net result was a 6.7 point recall@5 drop and a 0.041 MRR drop.

The latency cost scales with `k_in`, not directly with corpus size: scoring 50
pairs cost about 2.65 seconds on CPU. A single CPU worker can therefore handle
only about 0.37 queries/second before the cross-encoder becomes the bottleneck.
At 1 QPS this already needs about three parallel rerank workers; at 10 QPS it
needs about 27. Since recall also fell on this 1,200-document corpus, my
cross-over point is below this assignment corpus for general search. I would
only keep this reranker for low-volume, high-value queries where manual review
or answer quality matters more than latency, and I would otherwise use the
hybrid baseline plus caching or a cheaper learned reranker.
