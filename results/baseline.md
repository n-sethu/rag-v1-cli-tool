### baseline

**Search across all 84 filings**

| Split | Questions | Companies | Recall@5 | Recall@10 | MRR@10 | Right filing in top 5 |
| --- | --: | --: | --: | --: | --: | --: |
| tune | 71 | 16 | 0.028 (0.00–0.10) | 0.085 (0.03–0.17) | 0.024 (0.00–0.07) | 0.099 (0.02–0.19) |
| heldout | 79 | 16 | 0.051 (0.00–0.10) | 0.051 (0.00–0.10) | 0.028 (0.00–0.06) | 0.089 (0.02–0.17) |
| all | 150 | 32 | 0.040 (0.01–0.08) | 0.067 (0.03–0.11) | 0.026 (0.01–0.05) | 0.093 (0.04–0.15) |

**Search within the correct filing only**

| Split | Questions | Companies | Recall@5 | Recall@10 | MRR@10 |
| --- | --: | --: | --: | --: | --: |
| tune | 71 | 16 | 0.380 (0.28–0.49) | 0.465 (0.36–0.57) | 0.264 (0.19–0.34) |
| heldout | 79 | 16 | 0.380 (0.24–0.50) | 0.519 (0.37–0.66) | 0.304 (0.18–0.41) |
| all | 150 | 32 | 0.380 (0.30–0.46) | 0.493 (0.40–0.58) | 0.285 (0.21–0.36) |

Retrieval latency per query (all filings): p50 17 ms, p95 24 ms. 61349 chunks. Brackets: 95% CI from a company-clustered bootstrap.
