### hybrid

**Search across all 84 filings**

| Split | Questions | Companies | Recall@5 | Recall@10 | MRR@10 | Right filing in top 5 |
| --- | --: | --: | --: | --: | --: | --: |
| tune | 71 | 16 | 0.113 (0.04–0.20) | 0.127 (0.06–0.21) | 0.080 (0.03–0.16) | 0.282 (0.17–0.38) |
| heldout | 79 | 16 | 0.127 (0.00–0.25) | 0.139 (0.00–0.26) | 0.086 (0.00–0.17) | 0.329 (0.21–0.44) |
| all | 150 | 32 | 0.120 (0.05–0.20) | 0.133 (0.06–0.21) | 0.084 (0.03–0.14) | 0.307 (0.23–0.39) |

**Search within the correct filing only**

| Split | Questions | Companies | Recall@5 | Recall@10 | MRR@10 |
| --- | --: | --: | --: | --: | --: |
| tune | 71 | 16 | 0.380 (0.32–0.46) | 0.507 (0.42–0.60) | 0.257 (0.20–0.33) |
| heldout | 79 | 16 | 0.468 (0.28–0.61) | 0.557 (0.36–0.70) | 0.301 (0.17–0.41) |
| all | 150 | 32 | 0.427 (0.33–0.52) | 0.533 (0.43–0.63) | 0.280 (0.21–0.35) |

Retrieval latency per query (all filings): p50 19 ms, p95 27 ms. 61349 chunks. Brackets: 95% CI from a company-clustered bootstrap.
