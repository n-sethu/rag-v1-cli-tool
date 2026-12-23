from pathlib import Path

from langchain_core.documents import Document

from conftest import write_pdf
from rag_v1.ingest import assign_chunk_ids, ingest_file, ingest_files


def _texts(db, source: str) -> set[str]:
    return set(db.get(where={"source": source})["documents"])


def test_chunk_ids_are_deterministic_and_unique():
    def make():
        return [
            Document(page_content=t, metadata={"source": "a.pdf", "page": 0})
            for t in ["same", "same", "other"]
        ]

    ids1 = [d.metadata["id"] for d in assign_chunk_ids(make())]
    ids2 = [d.metadata["id"] for d in assign_chunk_ids(make())]
    assert ids1 == ids2
    assert len(set(ids1)) == 3  # repeated text on one page still gets distinct ids


def test_reingest_unchanged_file_is_a_noop(tmp_path: Path, db, settings):
    pdf = write_pdf(tmp_path / "a.pdf", ["alpha page", "beta page"])
    first = ingest_file(db, pdf, settings)
    second = ingest_file(db, pdf, settings)
    assert (first.status, first.added) == ("added", 2)
    assert second.status == "unchanged"
    assert len(db.get()["ids"]) == 2


def test_edited_file_leaves_no_stale_chunks(tmp_path: Path, db, settings):
    pdf = tmp_path / "a.pdf"
    write_pdf(pdf, ["old one", "kept page", "old three"])
    ingest_file(db, pdf, settings)

    write_pdf(pdf, ["new one", "kept page"])
    result = ingest_file(db, pdf, settings)

    assert result.status == "updated"
    assert _texts(db, pdf.as_posix()) == {"new one", "kept page"}
    assert result.removed == 2  # "old one" and "old three"


def test_other_files_are_untouched(tmp_path: Path, db, settings):
    a = write_pdf(tmp_path / "a.pdf", ["file a"])
    b = write_pdf(tmp_path / "b.pdf", ["file b"])
    ingest_files(db, [a, b], settings)
    write_pdf(a, ["file a v2"])
    ingest_file(db, a, settings)
    assert _texts(db, b.as_posix()) == {"file b"}


def test_failed_file_is_reported_not_raised(tmp_path: Path, db, settings):
    good = write_pdf(tmp_path / "good.pdf", ["fine"])
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"garbage")
    results = ingest_files(db, [bad, good], settings)
    assert [r.status for r in results] == ["failed", "added"]
    assert "Could not extract text" in results[0].error


def test_open_db_refuses_mismatched_embedding_settings(tmp_path: Path, db, settings):
    from dataclasses import replace

    import pytest
    from langchain_core.embeddings import DeterministicFakeEmbedding

    from rag_v1.ingest import EmbeddingMismatchError, open_db

    ingest_file(db, write_pdf(tmp_path / "a.pdf", ["text"]), settings)
    other = replace(settings, embed_prefixes=not settings.embed_prefixes)
    with pytest.raises(EmbeddingMismatchError, match="--reset"):
        open_db(other, DeterministicFakeEmbedding(size=32))
    open_db(settings, DeterministicFakeEmbedding(size=32))  # same settings still open
