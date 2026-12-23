# rag-v1-cli-tool

[![CI](https://github.com/n-sethu/rag-v1-cli-tool/actions/workflows/ci.yml/badge.svg)](https://github.com/n-sethu/rag-v1-cli-tool/actions/workflows/ci.yml)

Ask questions about your own PDFs. The tool extracts text page by page, stores chunk
embeddings in a local Chroma database and answers with a local Ollama model, citing the
file and page each piece of context came from.

## Setup

Needs [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com).

```bash
git clone https://github.com/n-sethu/rag-v1-cli-tool.git
cd rag-v1-cli-tool
uv sync

ollama pull nomic-embed-text
ollama pull mistral
```

Install with 
```bash
pip install -r requirements.txt
```
Update: I've found that uv works much faster than pip (parallel downloading in rust)

```bash
uv run rag ingest                 # choose PDFs from pdf_data/ interactively
uv run rag ingest --all           # or ingest all of them
uv run rag ingest path/to/a.pdf   # or name files directly
uv run rag ingest --reset --all   # wipe the database first

uv run rag query "What does the attention mechanism compute?"
```

Ingestion is idempotent. Re-running it on an unchanged file does nothing; on an edited
file it replaces that file's chunks, so old text is never returned. A PDF that no
extractor can read is reported as `failed` and the command exits non-zero.

Settings come from environment variables: `RAG_DATA_PATH` (default `pdf_data`),
`RAG_CHROMA_PATH` (`chroma`), `RAG_EMBED_MODEL` (`nomic-embed-text`) and
`RAG_LLM_MODEL` (`mistral`), `RAG_RETRIEVAL` (`hybrid`; or `vector`, `bm25`) and
`RAG_EMBED_PREFIXES` (`1`: add nomic's
`search_document:` / `search_query:` prefixes). The database records the embedding
settings it was built with and refuses to open under different ones, since mixed vectors
fail silently; rebuild with `rag ingest --reset --all`. Add `-v` for per-file loader logs.

Optional reranking (adds PyTorch, about 800 MB):

```bash
uv sync --extra rerank
RAG_RERANK_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2 uv run rag query "..."
```

## How it works

| Stage | Implementation |
| --- | --- |
| Text extraction | `pypdf`, falling back to `pypdfium2`; each failure is logged with its reason |
| Chunking | 800-character recursive splits with 80 characters of overlap |
| Chunk IDs | hash of source, page, position and text; each chunk stores the file's SHA-256 |
| Storage | Chroma, persisted to `chroma/` |
| Retrieval | hybrid: vector search and BM25, merged by reciprocal rank fusion (top 50 of each) |
| Reranking (optional) | cross-encoder over the top 50 hybrid results; off unless `RAG_RERANK_MODEL` is set |
| Answering | top 6 chunks, passed to the LLM with a context-only prompt |

Code is in [src/rag_v1/](src/rag_v1/). Models are passed in as arguments, so the tests
run with fake embeddings and a fake LLM and do not need Ollama.

## Retrieval benchmark

Retrieval is measured on the open-source subset of
[FinanceBench](https://github.com/patronus-ai/financebench) (Islam et al., 2023): 150
questions over 84 public company filings, each labelled with the page that holds the
evidence. The dataset is CC BY-NC 4.0, so it is downloaded at a pinned commit and never
committed here.

```bash
uv run rag-bench all   # download (160 MB), index (~20 min on an M-series Mac), evaluate
```

A question counts as a hit at k if any of the top k chunks comes from a labelled
evidence page. Questions are split by company into **tune** (for choosing changes) and
**held-out** (for reporting), so no company appears on both sides. With 16 companies per
split the intervals are wide; differences inside them are not evidence of anything.

### Baseline: nomic-embed-text, 800-character chunks, vector search

**Search across all 84 filings**

| Split | Questions | Recall@5 | Recall@10 | MRR@10 | Right filing in top 5 |
| --- | --: | --: | --: | --: | --: |
| tune | 71 | 0.03 (0.00–0.10) | 0.08 (0.03–0.17) | 0.02 (0.00–0.07) | 0.10 (0.02–0.19) |
| held-out | 79 | 0.05 (0.00–0.10) | 0.05 (0.00–0.10) | 0.03 (0.00–0.06) | 0.09 (0.02–0.17) |

**Search within the correct filing only**

| Split | Questions | Recall@5 | Recall@10 | MRR@10 |
| --- | --: | --: | --: | --: |
| tune | 71 | 0.38 (0.28–0.49) | 0.46 (0.36–0.57) | 0.26 (0.19–0.34) |
| held-out | 79 | 0.38 (0.24–0.50) | 0.52 (0.37–0.66) | 0.30 (0.18–0.41) |

Brackets are 95% intervals from a bootstrap that resamples whole companies. Retrieval
takes 19 ms at p50 and 26 ms at p95 per query over 61,349 chunks. Full per-question
output is in [results/baseline.json](results/baseline.json).

What this shows:

- **Finding the right filing is the main failure.** Across all filings the right
  document reaches the top 5 for only 9% of questions. "3M capital expenditure in
  FY2018" returns PepsiCo cash-flow pages: the embedding matches the kind of table, not
  the company or year.
- **Within the right filing, page ranking is middling:** an evidence page is in the top
  5 for 38% of questions.
- **The plumbing is not the problem.** Using a question's own evidence text as the
  query finds its page in the top 5 for 28 of 30 sampled questions.

### Experiments

One change at a time. Each is kept or dropped on the **tune** split; **held-out** is
reported to check the decision. Differences are paired per question, with a
company-clustered bootstrap 95% interval; reproduce any row with
`uv run rag-bench all --name <config>` then `uv run rag-bench compare --name <config> --split heldout`.

| Change | Recall@5, all filings (held-out) | Right filing in top 5 (held-out) | Recall@5, within filing (held-out) | Added p95 latency | Decision |
| --- | --: | --: | --: | --: | --- |
| Baseline | 0.051 | 0.089 | 0.380 | – | – |
| `prefixes`: nomic task prefixes | 0.076 (+0.025, 0.00 to +0.05) | 0.139 (+0.05, +0.01 to +0.09) | 0.392 (+0.01, −0.07 to +0.11) | 0 ms | Kept |
| `bm25`: BM25 keyword search instead of vectors | 0.127 (+0.05, −0.02 to +0.11) | 0.468 (+0.33, +0.21 to +0.45) | 0.342 (−0.05, −0.24 to +0.11) | ~0 ms | Dropped (worse on tune) |
| `hybrid`: vectors + BM25, reciprocal rank fusion | 0.127 (+0.05, 0.00 to +0.11) | 0.329 (+0.19, +0.08 to +0.32) | 0.468 (+0.08, −0.04 to +0.19) | +1 ms | Kept (default) |
| `rerank-minilm`: MiniLM-L6 cross-encoder over top 50 hybrid | 0.241 (+0.11, +0.05 to +0.18) | 0.570 (+0.24, +0.08 to +0.43) | 0.519 (+0.05, −0.08 to +0.19) | +87 ms | Kept (optional extra) |
| `rerank-bge`: bge-reranker-base over top 50 hybrid | 0.215 (+0.09, +0.02 to +0.18) | 0.570 (+0.24, +0.13 to +0.34) | 0.456 (−0.01, −0.12 to +0.10) | +563 ms | Dropped (worse than MiniLM on tune, 5× slower) |

**Prefixes.** nomic-embed-text was trained to expect `search_query:` and
`search_document:`, and neither the original code nor LangChain's Ollama wrapper adds
them. Adding them helps a little on both splits when searching all filings (tune recall@5
0.028 → 0.070) and changes nothing within a filing. It is a correctness fix more than an
improvement: the model still rarely finds the right company's filing.

**BM25 and hybrid.** Keyword search is what finds the right filing: BM25 alone puts it
in the top 5 for 47% of held-out questions, against 14% for vectors, because questions
name the company and fiscal year and embeddings blur both. But BM25 ranks pages within a
filing worse than vectors do, so on its own it lost on the tune split. Fusing the two
keeps most of each strength and beat vectors on every tune metric, so hybrid is the
default. Differences are against `prefixes`. Cost: building the BM25 index takes about
4 s for 61k chunks at startup; queries add about 1 ms.

Page-level recall across all filings is still only 0.13. Roughly, it is the chance of
finding the right filing times the chance of ranking the right page within it, and both
are well below 1.

**Reranking.** Differences are against `hybrid`. A cross-encoder reads the question and
each of the 50 candidate chunks together, rather than comparing two separate vectors.
The small MiniLM-L6 model helps most at finding the right filing (top-5 rate up 0.24 on
both splits). On held-out it nearly doubles page-level recall@5 (0.127 → 0.241), but on
tune recall@5 barely moves (+0.01, CI −0.04 to +0.08) while recall@10 rises. The two
splits disagree more than their size would suggest, so treat the held-out gain as an
upper estimate. The larger bge-reranker-base was worse than MiniLM on tune and five
times slower, so it was dropped. Because reranking costs about 90 ms per query and an
extra 800 MB install, it is an opt-in extra rather than the default. Latency was
measured on an Apple-silicon GPU (MPS); CPU-only machines will be slower.

## Development

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

## License

MIT. See [LICENSE.txt](LICENSE.txt).

## Contact

- GitHub: [@n-sethu](https://github.com/n-sethu)
- LinkedIn: [linkedin.com/in/nikhil-sethu/](https://linkedin.com/in/nikhil-sethu/)
