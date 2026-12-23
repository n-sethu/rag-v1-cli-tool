"""PDF text extraction: pypdf first, pypdfium2 as a fallback. Failures are reported, not hidden."""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document

log = logging.getLogger(__name__)


class PDFLoadError(Exception):
    """Raised when no extractor produced any text for a PDF."""


def _extract_pypdf(path: Path) -> list[str]:
    from pypdf import PdfReader

    return [page.extract_text() or "" for page in PdfReader(path).pages]


def _extract_pdfium(path: Path) -> list[str]:
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(path)
    try:
        return [page.get_textpage().get_text_range() for page in pdf]
    finally:
        pdf.close()


@dataclass(frozen=True)
class Extractor:
    name: str
    extract: Callable[[Path], list[str]]


EXTRACTORS: list[Extractor] = [
    Extractor("pypdf", _extract_pypdf),
    Extractor("pypdfium2", _extract_pdfium),
]


def load_pdf(path: str | Path, extractors: list[Extractor] | None = None) -> list[Document]:
    """Return one Document per page that has text. Page numbers in metadata are 0-based.

    Tries each extractor in turn; an extractor that raises or returns no text at all
    is logged and the next one is tried. Raises PDFLoadError if all of them fail.
    """
    path = Path(path)
    source = path.as_posix()
    errors: list[str] = []
    for extractor in extractors or EXTRACTORS:
        try:
            pages = extractor.extract(path)
        except Exception as exc:  # any parser bug should fall through to the next one
            errors.append(f"{extractor.name}: {type(exc).__name__}: {exc}")
            log.warning("%s failed on %s: %s", extractor.name, source, exc)
            continue
        docs = [
            Document(page_content=text, metadata={"source": source, "page": i})
            for i, text in enumerate(pages)
            if text.strip()
        ]
        if docs:
            log.info(
                "Loaded %s with %s (%d/%d pages with text)",
                source,
                extractor.name,
                len(docs),
                len(pages),
            )
            return docs
        errors.append(f"{extractor.name}: no extractable text in {len(pages)} pages")
        log.warning("%s found no text in %s", extractor.name, source)
    raise PDFLoadError(f"Could not extract text from {source} ({'; '.join(errors)})")
