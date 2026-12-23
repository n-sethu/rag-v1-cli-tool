from langchain_core.documents import Document

from rag_v1.retrieval import BM25Retriever, HybridRetriever, load_all_documents, tokenize


def _doc(text: str, source: str, i: int) -> Document:
    return Document(page_content=text, metadata={"source": source, "page": 0, "id": f"{source}{i}"})


DOCS = [
    _doc("3M capital expenditure was 1577 million in FY2018", "3m.pdf", 0),
    _doc("PepsiCo capital expenditure rose in FY2018", "pep.pdf", 1),
    _doc("3M revenue by segment", "3m.pdf", 2),
    _doc("unrelated text about weather", "pep.pdf", 3),
]


def test_tokenize_keeps_numbers_and_tickers_drops_stopwords():
    assert tokenize("What is the FY2018 capex for 3M?") == ["fy2018", "capex", "3m"]


def test_bm25_ranks_exact_terms_and_respects_source():
    bm25 = BM25Retriever(DOCS)
    assert bm25.search("3M capital expenditure FY2018", k=1)[0] is DOCS[0]
    in_pep = bm25.search("3M capital expenditure", k=5, source="pep.pdf")
    assert in_pep == [DOCS[1]]  # filtered to one file; zero-score chunks are dropped


def test_bm25_k_larger_than_corpus_and_empty_query():
    bm25 = BM25Retriever(DOCS)
    assert len(bm25.search("capital", k=50)) == 2
    assert bm25.search("the of and", k=5) == []


class _Fixed:
    def __init__(self, docs):
        self.docs = docs

    def search(self, query, k, source=None):
        return self.docs[:k]


def test_hybrid_rrf_rewards_agreement():
    a, b, c = DOCS[:3]
    hybrid = HybridRetriever([_Fixed([a, b]), _Fixed([c, b])], depth=10)
    assert hybrid.search("q", k=3)[0] is b  # ranked by both retrievers


def test_load_all_documents_pages_through_chroma(tmp_path, db, settings):
    from conftest import write_pdf
    from rag_v1.ingest import ingest_file

    ingest_file(db, write_pdf(tmp_path / "a.pdf", ["one", "two", "three"]), settings)
    docs = load_all_documents(db, batch=2)
    assert sorted(d.page_content for d in docs) == ["one", "three", "two"]


def test_rerank_reorders_candidates_by_score_and_passes_source():
    from rag_v1.retrieval import RerankRetriever

    seen = {}

    class Base:
        def search(self, query, k, source=None):
            seen["k"], seen["source"] = k, source
            return DOCS

    def scorer(query, passages):
        return [len(p) for p in passages]  # longest passage wins

    rr = RerankRetriever(Base(), scorer, candidates=20)
    out = rr.search("q", k=2, source="x.pdf")
    assert seen == {"k": 20, "source": "x.pdf"}
    assert out == sorted(DOCS, key=lambda d: len(d.page_content), reverse=True)[:2]
