from pathlib import Path

from langchain_core.language_models import FakeListLLM

from conftest import write_pdf
from rag_v1.ingest import ingest_file
from rag_v1.query import answer
from rag_v1.retrieval import build_retriever


def test_answer_returns_text_and_page_citations(tmp_path: Path, db, settings):
    pdf = write_pdf(tmp_path / "a.pdf", ["first page", "second page"])
    ingest_file(db, pdf, settings)

    llm = FakeListLLM(responses=["forty-two"])
    result = answer(build_retriever("hybrid", db), llm, "what is on the page?", k=2)

    assert result.text == "forty-two"
    assert {(c.source, c.page) for c in result.citations} == {
        (pdf.as_posix(), 1),
        (pdf.as_posix(), 2),
    }


def test_prefixed_embeddings_prefix_only_the_embedded_text():
    from langchain_core.embeddings import Embeddings

    from rag_v1.models import PrefixedEmbeddings

    class Recorder(Embeddings):
        seen: list[str] = []

        def embed_documents(self, texts):
            self.seen.extend(texts)
            return [[0.0] for _ in texts]

        def embed_query(self, text):
            self.seen.append(text)
            return [0.0]

    inner = Recorder()
    emb = PrefixedEmbeddings(inner, "doc: ", "q: ")
    emb.embed_documents(["a", "b"])
    emb.embed_query("c")
    assert inner.seen == ["doc: a", "doc: b", "q: c"]
