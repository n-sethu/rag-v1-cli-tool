### rerank-bge

**Search across all 84 filings**

| Split | Questions | Companies | Recall@5 | Recall@10 | MRR@10 | Right filing in top 5 |
| --- | --: | --: | --: | --: | --: | --: |
| tune | 71 | 16 | 0.099 (0.04–0.17) | 0.141 (0.07–0.21) | 0.074 (0.03–0.12) | 0.479 (0.33–0.61) |
| heldout | 79 | 16 | 0.215 (0.07–0.36) | 0.241 (0.09–0.39) | 0.172 (0.05–0.29) | 0.570 (0.44–0.68) |
| all | 150 | 32 | 0.160 (0.07–0.25) | 0.193 (0.10–0.28) | 0.125 (0.05–0.20) | 0.527 (0.43–0.62) |

**Search within the correct filing only**

| Split | Questions | Companies | Recall@5 | Recall@10 | MRR@10 |
| --- | --: | --: | --: | --: | --: |
| tune | 71 | 16 | 0.338 (0.24–0.46) | 0.507 (0.38–0.67) | 0.223 (0.16–0.31) |
| heldout | 79 | 16 | 0.456 (0.25–0.63) | 0.532 (0.33–0.71) | 0.290 (0.15–0.42) |
| all | 150 | 32 | 0.400 (0.29–0.51) | 0.520 (0.40–0.64) | 0.258 (0.18–0.34) |

Retrieval latency per query (all filings): p50 466 ms, p95 590 ms. 61349 chunks. Brackets: 95% CI from a company-clustered bootstrap.
