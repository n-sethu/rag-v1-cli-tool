"""Retrievers: vector (Chroma), BM25 keyword search, and a hybrid of the two.

All of them take an optional `source` to restrict the search to one file.
"""

import logging
import re
from typing import Protocol

import numpy as np
from langchain_chroma import Chroma
from langchain_core.documents import Document

# Small English stopword list; numbers and short tokens like "3m" are kept on purpose.
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "what",
        "which",
        "with",
        "how",
        "does",
        "did",
        "do",
        "their",
        "they",
        "than",
        "then",
        "there",
        "these",
        "those",
    ]
)
_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class Retriever(Protocol):
    def search(self, query: str, k: int, source: str | None = None) -> list[Document]: ...


class VectorRetriever:
    def __init__(self, db: Chroma):
        self.db = db

    def search(self, query: str, k: int, source: str | None = None) -> list[Document]:
        where = {"source": source} if source else None
        return self.db.similarity_search(query, k=k, filter=where)


def load_all_documents(db: Chroma, batch: int = 5000) -> list[Document]:
    """Read every chunk back out of Chroma, in batches (one big get() exceeds SQLite limits)."""
    docs: list[Document] = []
    offset = 0
    while True:
        got = db._collection.get(include=["documents", "metadatas"], limit=batch, offset=offset)
        if not got["ids"]:
            return docs
        docs += [
            Document(page_content=text, metadata=meta or {})
            for text, meta in zip(got["documents"], got["metadatas"], strict=True)
        ]
        offset += batch


class BM25Retriever:
    """In-memory BM25 over the same chunks the vector store holds."""

    def __init__(self, docs: list[Document]):
        import bm25s

        # bm25s sets its own logger to DEBUG on import; quiet it.
        logging.getLogger("bm25s").setLevel(logging.WARNING)
        self.docs = docs
        self.sources = np.array([d.metadata.get("source", "") for d in docs])
        self.index = bm25s.BM25()
        self.index.index([tokenize(d.page_content) for d in docs], show_progress=False)

    @classmethod
    def from_chroma(cls, db: Chroma) -> "BM25Retriever":
        return cls(load_all_documents(db))

    def search(self, query: str, k: int, source: str | None = None) -> list[Document]:
        tokens = tokenize(query)
        if not tokens or not self.docs:
            return []
        scores = self.index.get_scores(tokens)
        if source is not None:
            scores = np.where(self.sources == source, scores, -np.inf)
        top = np.argpartition(-scores, min(k, len(scores) - 1))[:k]
        top = top[np.argsort(-scores[top])]
        return [self.docs[i] for i in top if np.isfinite(scores[i]) and scores[i] > 0]


class HybridRetriever:
    """Reciprocal rank fusion: score = sum over retrievers of 1 / (rrf_k + rank).

    RRF needs no score calibration between BM25 and vector distances, which is why it
    is the usual first choice for combining them.
    """

    def __init__(self, retrievers: list[Retriever], depth: int = 50, rrf_k: int = 60):
        self.retrievers = retrievers
        self.depth = depth
        self.rrf_k = rrf_k

    def search(self, query: str, k: int, source: str | None = None) -> list[Document]:
        scores: dict[str, float] = {}
        by_id: dict[str, Document] = {}
        for retriever in self.retrievers:
            for rank, doc in enumerate(retriever.search(query, self.depth, source), start=1):
                key = doc.metadata.get("id") or doc.page_content
                by_id.setdefault(key, doc)
                scores[key] = scores.get(key, 0.0) + 1.0 / (self.rrf_k + rank)
        ranked = sorted(scores, key=scores.__getitem__, reverse=True)[:k]
        return [by_id[key] for key in ranked]


def build_retriever(kind: str, db: Chroma) -> Retriever:
    if kind == "vector":
        return VectorRetriever(db)
    if kind == "bm25":
        return BM25Retriever.from_chroma(db)
    if kind == "hybrid":
        return HybridRetriever([VectorRetriever(db), BM25Retriever.from_chroma(db)])
    raise ValueError(f"Unknown retrieval kind: {kind}")
