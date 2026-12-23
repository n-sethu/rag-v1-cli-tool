"""Retrieval and answer generation."""

from dataclasses import dataclass

from langchain_core.language_models import BaseLLM

from rag_v1.retrieval import Retriever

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
    rank: int


@dataclass
class Answer:
    text: str
    citations: list[Citation]


def answer(retriever: Retriever, llm: BaseLLM, question: str, k: int = 6) -> Answer:
    docs = retriever.search(question, k)
    context = "\n\n---\n\n".join(doc.page_content for doc in docs)
    text = llm.invoke(PROMPT_TEMPLATE.format(context=context, question=question))
    citations = [
        Citation(
            source=doc.metadata.get("source", "?"),
            page=int(doc.metadata.get("page", 0)) + 1,
            chunk_id=doc.metadata.get("id", ""),
            rank=rank,
        )
        for rank, doc in enumerate(docs, start=1)
    ]
    return Answer(text=text, citations=citations)
