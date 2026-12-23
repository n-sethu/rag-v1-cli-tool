"""Settings, overridable with environment variables."""

import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    chroma_path: str = field(default_factory=lambda: _env("RAG_CHROMA_PATH", "chroma"))
    data_path: str = field(default_factory=lambda: _env("RAG_DATA_PATH", "pdf_data"))
    embed_model: str = field(default_factory=lambda: _env("RAG_EMBED_MODEL", "nomic-embed-text"))
    llm_model: str = field(default_factory=lambda: _env("RAG_LLM_MODEL", "mistral"))
    # nomic-embed-text was trained with task prefixes; see PrefixedEmbeddings.
    embed_prefixes: bool = field(
        default_factory=lambda: _env("RAG_EMBED_PREFIXES", "1").lower() in ("1", "true", "yes")
    )
    # vector, bm25 or hybrid (reciprocal rank fusion of the two); see the README results.
    retrieval: str = field(default_factory=lambda: _env("RAG_RETRIEVAL", "hybrid"))
    # Cross-encoder applied to the top `rerank_candidates`; empty means no reranking.
    rerank_model: str = field(default_factory=lambda: _env("RAG_RERANK_MODEL", ""))
    rerank_candidates: int = 50
    chunk_size: int = 800
    chunk_overlap: int = 80
    top_k: int = 6
