from pathlib import Path

from langchain_core.language_models import FakeListLLM

from conftest import write_pdf
from rag_v1.ingest import ingest_file
from rag_v1.query import answer


def test_answer_returns_text_and_page_citations(tmp_path: Path, db, settings):
    pdf = write_pdf(tmp_path / "a.pdf", ["first page", "second page"])
    ingest_file(db, pdf, settings)

    llm = FakeListLLM(responses=["forty-two"])
    result = answer(db, llm, "what is on the page?", k=2)

    assert result.text == "forty-two"
    assert {(c.source, c.page) for c in result.citations} == {
        (pdf.as_posix(), 1),
        (pdf.as_posix(), 2),
    }
