### prefixes

**Search across all 84 filings**

| Split | Questions | Companies | Recall@5 | Recall@10 | MRR@10 | Right filing in top 5 |
| --- | --: | --: | --: | --: | --: | --: |
| tune | 71 | 16 | 0.070 (0.01–0.15) | 0.113 (0.05–0.18) | 0.045 (0.01–0.11) | 0.127 (0.05–0.21) |
| heldout | 79 | 16 | 0.076 (0.00–0.15) | 0.101 (0.00–0.19) | 0.045 (0.00–0.09) | 0.139 (0.05–0.24) |
| all | 150 | 32 | 0.073 (0.03–0.12) | 0.107 (0.05–0.16) | 0.045 (0.01–0.08) | 0.133 (0.07–0.20) |

**Search within the correct filing only**

| Split | Questions | Companies | Recall@5 | Recall@10 | MRR@10 |
| --- | --: | --: | --: | --: | --: |
| tune | 71 | 16 | 0.338 (0.24–0.46) | 0.479 (0.38–0.59) | 0.253 (0.17–0.34) |
| heldout | 79 | 16 | 0.392 (0.23–0.53) | 0.468 (0.29–0.61) | 0.267 (0.14–0.38) |
| all | 150 | 32 | 0.367 (0.27–0.46) | 0.473 (0.37–0.56) | 0.260 (0.19–0.33) |

Retrieval latency per query (all filings): p50 19 ms, p95 27 ms. 61349 chunks. Brackets: 95% CI from a company-clustered bootstrap.
