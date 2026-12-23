from pathlib import Path

import pytest

from conftest import write_pdf
from rag_v1.loading import EXTRACTORS, Extractor, PDFLoadError, load_pdf


def test_both_extractors_read_text(tmp_path: Path):
    pdf = write_pdf(tmp_path / "a.pdf", ["Revenue was 42 million", "Costs were 7 million"])
    for extractor in EXTRACTORS:
        docs = load_pdf(pdf, [extractor])
        assert [d.metadata["page"] for d in docs] == [0, 1], extractor.name
        assert "Revenue" in docs[0].page_content
        assert docs[0].metadata["source"] == pdf.as_posix()


def test_falls_back_when_first_extractor_raises(tmp_path: Path, caplog):
    pdf = write_pdf(tmp_path / "a.pdf", ["hello world"])

    def broken(_):
        raise RuntimeError("boom")

    docs = load_pdf(pdf, [Extractor("broken", broken), EXTRACTORS[1]])
    assert "hello" in docs[0].page_content
    assert "broken failed" in caplog.text


def test_all_extractors_failing_raises_with_reasons(tmp_path: Path):
    pdf = write_pdf(tmp_path / "blank.pdf", [""])
    with pytest.raises(PDFLoadError, match="pypdf: no extractable text"):
        load_pdf(pdf)


def test_corrupt_file_raises(tmp_path: Path):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"not a pdf")
    with pytest.raises(PDFLoadError, match="pypdfium2"):
        load_pdf(bad)
