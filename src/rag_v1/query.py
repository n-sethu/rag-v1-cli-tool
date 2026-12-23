"""Retrieval and answer generation."""

from dataclasses import dataclass

from langchain_chroma import Chroma
from langchain_core.language_models import BaseLLM

PROMPT_TEMPLATE = """Answer the question based only on the following context:

{context}

---

Answer the question based on the above context: {question}
"""


@dataclass
class Citation:
    source: str
    page: int  # 1-based, for display
    chunk_id: str
    score: float


@dataclass
class Answer:
    text: str
    citations: list[Citation]


def retrieve(db: Chroma, question: str, k: int) -> list[tuple]:
    return db.similarity_search_with_score(question, k=k)


def answer(db: Chroma, llm: BaseLLM, question: str, k: int = 6) -> Answer:
    results = retrieve(db, question, k)
    context = "\n\n---\n\n".join(doc.page_content for doc, _ in results)
    text = llm.invoke(PROMPT_TEMPLATE.format(context=context, question=question))
    citations = [
        Citation(
            source=doc.metadata.get("source", "?"),
            page=int(doc.metadata.get("page", 0)) + 1,
            chunk_id=doc.metadata.get("id", ""),
            score=float(score),
        )
        for doc, score in results
    ]
    return Answer(text=text, citations=citations)
