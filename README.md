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
`RAG_LLM_MODEL` (`mistral`). Add `-v` for per-file loader logs.

## How it works

| Stage | Implementation |
| --- | --- |
| Text extraction | `pypdf`, falling back to `pypdfium2`; each failure is logged with its reason |
| Chunking | 800-character recursive splits with 80 characters of overlap |
| Chunk IDs | hash of source, page, position and text; each chunk stores the file's SHA-256 |
| Storage | Chroma, persisted to `chroma/` |
| Answering | top 6 chunks by vector distance, passed to the LLM with a context-only prompt |

Code is in [src/rag_v1/](src/rag_v1/). Models are passed in as arguments, so the tests
run with fake embeddings and a fake LLM and do not need Ollama.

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
