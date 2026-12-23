"""Model factories. Everything else takes models as arguments, so tests can pass fakes."""

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseLLM

from rag_v1.config import Settings


def get_embeddings(settings: Settings) -> Embeddings:
    from langchain_ollama import OllamaEmbeddings

    return OllamaEmbeddings(model=settings.embed_model)


def get_llm(settings: Settings) -> BaseLLM:
    from langchain_ollama import OllamaLLM

    return OllamaLLM(model=settings.llm_model)
