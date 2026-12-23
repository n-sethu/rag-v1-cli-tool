"""Chunking and idempotent writes to Chroma.

Each chunk's ID is a hash of its source, page, position and text, and each chunk
records the SHA-256 of the file it came from. Re-ingesting a file:
  * does nothing if the file hash is unchanged;
  * otherwise upserts the new chunks, then deletes that file's chunks that are no
    longer produced, so edited files never leave stale text behind.
"""

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_v1.config import Settings
from rag_v1.loading import load_pdf

log = logging.getLogger(__name__)

# Chroma rejects very large single writes; stay well under its max batch size.
WRITE_BATCH = 1000


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def split_documents(docs: list[Document], settings: Settings) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
    )
    return splitter.split_documents(docs)


def assign_chunk_ids(chunks: list[Document]) -> list[Document]:
    """Set metadata['id'] from source, page, position on the page and content."""
    position: dict[tuple, int] = {}
    for chunk in chunks:
        key = (chunk.metadata.get("source"), chunk.metadata.get("page"))
        idx = position.get(key, 0)
        position[key] = idx + 1
        chunk.metadata["chunk_index"] = idx
        raw = f"{key[0]}\x00{key[1]}\x00{idx}\x00{chunk.page_content}"
        chunk.metadata["id"] = hashlib.sha256(raw.encode()).hexdigest()[:32]
    return chunks


def open_db(settings: Settings, embeddings: Embeddings) -> Chroma:
    return Chroma(persist_directory=settings.chroma_path, embedding_function=embeddings)


@dataclass
class IngestResult:
    source: str
    status: str  # "added", "updated", "unchanged" or "failed"
    added: int = 0
    removed: int = 0
    error: str | None = None


def ingest_file(db: Chroma, path: str | Path, settings: Settings) -> IngestResult:
    source = Path(path).as_posix()
    digest = file_sha256(path)

    existing = db.get(where={"source": source}, include=["metadatas"])
    old_ids = set(existing["ids"])
    old_hashes = {m.get("file_sha256") for m in existing["metadatas"]}
    if old_ids and old_hashes == {digest}:
        return IngestResult(source, "unchanged")

    chunks = assign_chunk_ids(split_documents(load_pdf(path), settings))
    for chunk in chunks:
        chunk.metadata["file_sha256"] = digest
    new_ids = [c.metadata["id"] for c in chunks]

    for start in range(0, len(chunks), WRITE_BATCH):
        db.add_documents(
            chunks[start : start + WRITE_BATCH], ids=new_ids[start : start + WRITE_BATCH]
        )
    stale = sorted(old_ids - set(new_ids))
    for start in range(0, len(stale), WRITE_BATCH):
        db.delete(ids=stale[start : start + WRITE_BATCH])

    status = "updated" if old_ids else "added"
    return IngestResult(source, status, added=len(set(new_ids) - old_ids), removed=len(stale))


def ingest_files(db: Chroma, paths: list[str | Path], settings: Settings) -> list[IngestResult]:
    results = []
    for path in paths:
        try:
            results.append(ingest_file(db, path, settings))
        except Exception as exc:
            log.error("Failed to ingest %s: %s", path, exc)
            results.append(IngestResult(Path(path).as_posix(), "failed", error=str(exc)))
    return results
