### rerank-minilm

**Search across all 84 filings**

| Split | Questions | Companies | Recall@5 | Recall@10 | MRR@10 | Right filing in top 5 |
| --- | --: | --: | --: | --: | --: | --: |
| tune | 71 | 16 | 0.127 (0.05–0.21) | 0.169 (0.10–0.25) | 0.079 (0.03–0.13) | 0.521 (0.37–0.66) |
| heldout | 79 | 16 | 0.241 (0.11–0.36) | 0.291 (0.15–0.43) | 0.150 (0.04–0.26) | 0.570 (0.42–0.71) |
| all | 150 | 32 | 0.187 (0.10–0.27) | 0.233 (0.14–0.32) | 0.117 (0.05–0.19) | 0.547 (0.45–0.65) |

**Search within the correct filing only**

| Split | Questions | Companies | Recall@5 | Recall@10 | MRR@10 |
| --- | --: | --: | --: | --: | --: |
| tune | 71 | 16 | 0.423 (0.32–0.55) | 0.549 (0.44–0.68) | 0.336 (0.26–0.43) |
| heldout | 79 | 16 | 0.519 (0.35–0.68) | 0.620 (0.44–0.78) | 0.380 (0.24–0.52) |
| all | 150 | 32 | 0.473 (0.37–0.58) | 0.587 (0.48–0.69) | 0.359 (0.28–0.44) |

Retrieval latency per query (all filings): p50 92 ms, p95 114 ms. 61349 chunks. Brackets: 95% CI from a company-clustered bootstrap.
