"""End-to-end check against a real Ollama server. Skipped when Ollama is not running.

Run on its own with: uv run pytest -m ollama
"""

import json
import urllib.request
from pathlib import Path

import pytest

from conftest import write_pdf
from rag_v1.config import Settings
from rag_v1.ingest import ingest_file, open_db
from rag_v1.models import get_embeddings, get_llm
from rag_v1.query import answer
from rag_v1.retrieval import build_retriever


def _ollama_models() -> set[str]:
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=1) as resp:
            return {m["name"].split(":")[0] for m in json.load(resp)["models"]}
    except OSError:
        return set()


SETTINGS = Settings()
pytestmark = [
    pytest.mark.ollama,
    pytest.mark.skipif(
        not {SETTINGS.embed_model, SETTINGS.llm_model} <= _ollama_models(),
        reason="Ollama not running or models not pulled",
    ),
]


def test_ingest_and_answer_with_real_models(tmp_path: Path):
    settings = Settings(chroma_path=str(tmp_path / "chroma"))
    pdf = write_pdf(
        tmp_path / "facts.pdf",
        [
            "The Zorblax reactor was commissioned in 1987 in Lund.",
            "Quarterly revenue at Mellow Foods was 42 million dollars.",
        ],
    )
    db = open_db(settings, get_embeddings(settings))
    assert ingest_file(db, pdf, settings).status == "added"

    result = answer(
        build_retriever("hybrid", db),
        get_llm(settings),
        "When was the Zorblax reactor commissioned?",
        k=1,
    )
    assert result.citations[0].page == 1
    assert "1987" in result.text
