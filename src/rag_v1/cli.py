"""Command line: `rag ingest` and `rag query`."""

import argparse
import logging
import shutil
import sys
from pathlib import Path

from rag_v1.config import Settings


def _pick_pdfs(data_path: str) -> list[Path]:
    pdfs = sorted(Path(data_path).glob("*.pdf"))
    if not pdfs:
        sys.exit(f"No PDFs found in '{data_path}'.")
    for i, pdf in enumerate(pdfs):
        print(f"{i}: {pdf.name}")
    raw = input("Enter comma-separated indices of PDFs to load (e.g. 0,2), or 'all': ").strip()
    if raw.lower() == "all":
        return pdfs
    chosen = [pdfs[int(t)] for t in raw.split(",") if t.strip().isdigit() and int(t) < len(pdfs)]
    if not chosen:
        sys.exit("No valid PDFs selected.")
    return chosen


def cmd_ingest(args: argparse.Namespace, settings: Settings) -> int:
    from rag_v1.ingest import ingest_files, open_db
    from rag_v1.models import get_embeddings

    if args.reset and Path(settings.chroma_path).exists():
        shutil.rmtree(settings.chroma_path)
        print(f"Cleared database at '{settings.chroma_path}'.")

    if args.paths:
        paths = list(args.paths)
    elif args.all:
        paths = sorted(Path(settings.data_path).glob("*.pdf"))
    else:
        paths = _pick_pdfs(settings.data_path)

    db = open_db(settings, get_embeddings(settings))
    results = ingest_files(db, paths, settings)
    for r in results:
        detail = r.error if r.status == "failed" else f"+{r.added} / -{r.removed} chunks"
        print(f"{r.status:>9}  {r.source}  ({detail})")
    return 1 if any(r.status == "failed" for r in results) else 0


def cmd_query(args: argparse.Namespace, settings: Settings) -> int:
    from rag_v1.ingest import open_db
    from rag_v1.models import get_embeddings, get_llm
    from rag_v1.query import answer
    from rag_v1.retrieval import build_retriever

    db = open_db(settings, get_embeddings(settings))
    retriever = build_retriever(
        args.retrieval or settings.retrieval,
        db,
        rerank_model=settings.rerank_model or None,
        candidates=settings.rerank_candidates,
    )
    result = answer(retriever, get_llm(settings), args.question, k=args.k or settings.top_k)
    print(f"Response: {result.text}\n\nSources:")
    for c in result.citations:
        print(f"  {c.rank}. {c.source}, page {c.page}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Add or update PDFs in the vector database.")
    p_ingest.add_argument("paths", nargs="*", help="PDF files (default: choose interactively)")
    p_ingest.add_argument("--all", action="store_true", help="Ingest every PDF in the data folder")
    p_ingest.add_argument("--reset", action="store_true", help="Delete the database first")

    p_query = sub.add_parser("query", help="Ask a question.")
    p_query.add_argument("question")
    p_query.add_argument("-k", type=int, default=None, help="Chunks to retrieve")
    p_query.add_argument(
        "--retrieval", choices=["vector", "bm25", "hybrid"], default=None, help="Default: hybrid"
    )

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    settings = Settings()
    handler = cmd_ingest if args.command == "ingest" else cmd_query
    return handler(args, settings)


if __name__ == "__main__":
    sys.exit(main())
