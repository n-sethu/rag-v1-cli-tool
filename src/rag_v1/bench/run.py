"""`rag-bench`: download FinanceBench, index it, and score retrieval.

uv run rag-bench all            # download + index + evaluate (the baseline table)
uv run rag-bench download|index|evaluate
"""

import argparse
import json
import logging
import statistics
import sys
import time
from dataclasses import replace
from pathlib import Path

from rag_v1.bench.financebench import COMMIT, download, load_questions, split_by_company
from rag_v1.bench.metrics import (
    cluster_bootstrap_ci,
    paired_diff_ci,
    recall_at_k,
    reciprocal_rank,
)
from rag_v1.config import Settings
from rag_v1.retrieval import build_retriever

DATA_DIR = Path("data/financebench")
RESULTS_DIR = Path("results")
DEPTH = 10


# Each named configuration is one change from the baseline (or from an earlier winner).
# "index" names the vector store it reads; configs that only change retrieval share one.
CONFIGS: dict[str, dict] = {
    "baseline": {"index": "baseline", "retrieval": "vector", "settings": {"embed_prefixes": False}},
    "prefixes": {"index": "prefixes", "retrieval": "vector", "settings": {"embed_prefixes": True}},
    "bm25": {"index": "prefixes", "retrieval": "bm25", "settings": {"embed_prefixes": True}},
    "hybrid": {"index": "prefixes", "retrieval": "hybrid", "settings": {"embed_prefixes": True}},
    # Rerank the top 50 hybrid results with a cross-encoder (needs `--extra rerank`).
    "rerank-minilm": {
        "index": "prefixes",
        "retrieval": "hybrid",
        "rerank": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "settings": {"embed_prefixes": True},
    },
    "rerank-bge": {
        "index": "prefixes",
        "retrieval": "hybrid",
        "rerank": "BAAI/bge-reranker-base",
        "settings": {"embed_prefixes": True},
    },
}


def bench_settings(name: str) -> Settings:
    if name not in CONFIGS:
        sys.exit(f"Unknown config '{name}'. Known: {', '.join(CONFIGS)}")
    config = CONFIGS[name]
    return replace(
        Settings(), chroma_path=str(DATA_DIR / f"chroma-{config['index']}"), **config["settings"]
    )


def index(name: str) -> None:
    name = CONFIGS[name]["index"]
    from rag_v1.ingest import ingest_files, open_db
    from rag_v1.models import get_embeddings

    settings = bench_settings(name)
    pdfs = sorted({DATA_DIR / "pdfs" / f"{q.doc_name}.pdf" for q in load_questions(DATA_DIR)})
    db = open_db(settings, get_embeddings(settings))
    start = time.perf_counter()
    for i, pdf in enumerate(pdfs, 1):
        [r] = ingest_files(db, [pdf], settings)
        print(f"[{i}/{len(pdfs)}] {r.status:>9} {pdf.name} (+{r.added})", flush=True)
        if r.status == "failed":
            print(f"    {r.error}", file=sys.stderr)
    print(f"Indexed in {time.perf_counter() - start:.0f}s; {db._collection.count()} chunks")


def _model_digest(model: str) -> str | None:
    try:
        import ollama

        want = model if ":" in model else f"{model}:latest"
        return next((m.digest[:12] for m in ollama.list().models if m.model == want), None)
    except Exception:
        return None


def evaluate(name: str) -> dict:
    from rag_v1.ingest import open_db
    from rag_v1.models import get_embeddings

    settings = bench_settings(name)
    db = open_db(settings, get_embeddings(settings))
    n_chunks = db._collection.count()
    if n_chunks == 0:
        sys.exit(f"Index '{name}' is empty; run `rag-bench index` first.")
    questions = load_questions(DATA_DIR)
    split = split_by_company(questions)
    retrieval = CONFIGS[name]["retrieval"]
    start = time.perf_counter()
    rerank = CONFIGS[name].get("rerank")
    retriever = build_retriever(retrieval, db, rerank_model=rerank)
    build_s = time.perf_counter() - start

    rows, latencies = [], []
    for q in questions:
        start = time.perf_counter()
        results = retriever.search(q.question, k=DEPTH)
        latencies.append((time.perf_counter() - start) * 1000)
        retrieved = [(Path(d.metadata["source"]).stem, d.metadata["page"]) for d in results]
        page_hits = [doc == q.doc_name and page in q.evidence_pages for doc, page in retrieved]
        doc_hits = [doc == q.doc_name for doc, _ in retrieved]
        # Same query, restricted to the correct filing: isolates page ranking from doc finding.
        source = (DATA_DIR / "pdfs" / f"{q.doc_name}.pdf").as_posix()
        in_doc = retriever.search(q.question, k=DEPTH, source=source)
        in_doc_hits = [d.metadata["page"] in q.evidence_pages for d in in_doc]
        rows.append(
            {
                "id": q.id,
                "company": q.company,
                "split": split[q.company],
                "question_type": q.question_type,
                "recall@5": recall_at_k(page_hits, 5),
                "recall@10": recall_at_k(page_hits, 10),
                "mrr@10": reciprocal_rank(page_hits),
                "doc_recall@5": recall_at_k(doc_hits, 5),
                "in_doc_recall@5": recall_at_k(in_doc_hits, 5),
                "in_doc_recall@10": recall_at_k(in_doc_hits, 10),
                "in_doc_mrr@10": reciprocal_rank(in_doc_hits),
                "retrieved": retrieved,
            }
        )

    metrics = [
        "recall@5",
        "recall@10",
        "mrr@10",
        "doc_recall@5",
        "in_doc_recall@5",
        "in_doc_recall@10",
        "in_doc_mrr@10",
    ]
    summary = {}
    for subset in ["tune", "heldout", "all"]:
        sub = [r for r in rows if subset == "all" or r["split"] == subset]
        summary[subset] = {"n_questions": len(sub), "n_companies": len({r["company"] for r in sub})}
        for m in metrics:
            values = [r[m] for r in sub]
            lo, hi = cluster_bootstrap_ci(values, [r["company"] for r in sub])
            summary[subset][m] = {"mean": sum(values) / len(values), "ci95": [lo, hi]}

    lat = sorted(latencies)
    report = {
        "config": name,
        "settings": {
            "embed_model": settings.embed_model,
            "embed_model_digest": _model_digest(settings.embed_model),
            "embed_prefixes": settings.embed_prefixes,
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "retrieval": retrieval,
            "rerank_model": rerank,
            "rerank_device": getattr(getattr(retriever, "scorer", None), "device", None),
            "retriever_build_s": round(build_s, 2),
            "n_chunks": n_chunks,
        },
        "dataset": f"FinanceBench open-source, commit {COMMIT[:7]}",
        "summary": summary,
        "latency_ms": {
            "p50": statistics.median(lat),
            "p95": lat[int(0.95 * (len(lat) - 1))],
        },
        "split": split,
        "questions": rows,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / f"{name}.json").write_text(json.dumps(report, indent=1))
    table = format_table(report)
    (RESULTS_DIR / f"{name}.md").write_text(table)
    print(table)
    return report


def format_table(report: dict) -> str:
    def cell(m: dict) -> str:
        return f"{m['mean']:.3f} ({m['ci95'][0]:.2f}–{m['ci95'][1]:.2f})"

    def table(title: str, cols: list[tuple[str, str]]) -> list[str]:
        out = [
            f"**{title}**",
            "",
            "| Split | Questions | Companies | " + " | ".join(h for h, _ in cols) + " |",
            "| --- | --: | --: |" + " --: |" * len(cols),
        ]
        for subset, s in report["summary"].items():
            cells = " | ".join(cell(s[key]) for _, key in cols)
            out.append(f"| {subset} | {s['n_questions']} | {s['n_companies']} | {cells} |")
        return out + [""]

    lat = report["latency_ms"]
    lines = [f"### {report['config']}", ""]
    lines += table(
        "Search across all 84 filings",
        [
            ("Recall@5", "recall@5"),
            ("Recall@10", "recall@10"),
            ("MRR@10", "mrr@10"),
            ("Right filing in top 5", "doc_recall@5"),
        ],
    )
    lines += table(
        "Search within the correct filing only",
        [
            ("Recall@5", "in_doc_recall@5"),
            ("Recall@10", "in_doc_recall@10"),
            ("MRR@10", "in_doc_mrr@10"),
        ],
    )
    lines += [
        f"Retrieval latency per query (all filings): p50 {lat['p50']:.0f} ms, "
        f"p95 {lat['p95']:.0f} ms. {report['settings']['n_chunks']} chunks. "
        "Brackets: 95% CI from a company-clustered bootstrap.",
        "",
    ]
    return "\n".join(lines)


COMPARE_METRICS = ["recall@5", "recall@10", "mrr@10", "doc_recall@5", "in_doc_recall@5"]


def compare(base: str, other: str, subset: str) -> str:
    """Paired per-question difference between two evaluated configurations."""
    a = json.loads((RESULTS_DIR / f"{base}.json").read_text())["questions"]
    b = {r["id"]: r for r in json.loads((RESULTS_DIR / f"{other}.json").read_text())["questions"]}
    rows = [r for r in a if subset == "all" or r["split"] == subset]
    lines = [
        f"**{other} vs {base}, {subset} ({len(rows)} questions)**",
        "",
        f"| Metric | {base} | {other} | Difference (95% CI) |",
        "| --- | --: | --: | --: |",
    ]
    for m in COMPARE_METRICS:
        xs = [r[m] for r in rows]
        ys = [b[r["id"]][m] for r in rows]
        diff, lo, hi = paired_diff_ci(xs, ys, [r["company"] for r in rows])
        lines.append(
            f"| {m} | {sum(xs) / len(xs):.3f} | {sum(ys) / len(ys):.3f} | "
            f"{diff:+.3f} ({lo:+.2f} to {hi:+.2f}) |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag-bench")
    parser.add_argument("step", choices=["download", "index", "evaluate", "all", "compare"])
    parser.add_argument("--name", default="baseline", choices=list(CONFIGS))
    parser.add_argument("--against", default="baseline", help="Config to compare --name with")
    parser.add_argument("--split", default="tune", choices=["tune", "heldout", "all"])
    args = parser.parse_args(argv)

    if args.step == "compare":
        print(compare(args.against, args.name, args.split))
        return 0
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    if args.step in ("download", "all"):
        download(DATA_DIR)
    if args.step in ("index", "all"):
        index(args.name)
    if args.step in ("evaluate", "all"):
        evaluate(args.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
