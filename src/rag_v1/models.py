"""Model factories. Everything else takes models as arguments, so tests can pass fakes."""

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseLLM

from rag_v1.config import Settings

# Task prefixes from the nomic-embed-text model card.
NOMIC_DOC_PREFIX = "search_document: "
NOMIC_QUERY_PREFIX = "search_query: "


class PrefixedEmbeddings(Embeddings):
    """Adds a fixed prefix to documents and queries before embedding them.

    Only the embedded text changes; the text stored alongside the vector does not.
    """

    def __init__(self, inner: Embeddings, doc_prefix: str, query_prefix: str):
        self.inner = inner
        self.doc_prefix = doc_prefix
        self.query_prefix = query_prefix

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.inner.embed_documents([self.doc_prefix + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self.inner.embed_query(self.query_prefix + text)


def get_embeddings(settings: Settings) -> Embeddings:
    from langchain_ollama import OllamaEmbeddings

    embeddings: Embeddings = OllamaEmbeddings(model=settings.embed_model)
    if settings.embed_prefixes:
        embeddings = PrefixedEmbeddings(embeddings, NOMIC_DOC_PREFIX, NOMIC_QUERY_PREFIX)
    return embeddings


def get_llm(settings: Settings) -> BaseLLM:
    from langchain_ollama import OllamaLLM

    return OllamaLLM(model=settings.llm_model)
