"""Download FinanceBench, load its questions and split them by company.

FinanceBench (Islam et al., 2023, arXiv:2311.11944) is released by Patronus AI under
CC BY-NC 4.0. The files are fetched at a pinned commit and never committed here.
"""

import json
import logging
import random
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

COMMIT = "cc39aeb4afdf33909ee1412188bf89035950c2eb"
RAW = f"https://raw.githubusercontent.com/patronus-ai/financebench/{COMMIT}"
QUESTIONS_FILE = "financebench_open_source.jsonl"


@dataclass(frozen=True)
class Question:
    id: str
    company: str
    doc_name: str
    question: str
    answer: str
    question_type: str
    evidence_pages: frozenset[int]  # 0-based, same convention as our loader


def _fetch(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as f:
                while block := resp.read(1 << 20):
                    f.write(block)
            tmp.rename(dest)
            return
        except OSError as exc:
            log.warning("Download failed (%s, attempt %d): %s", url, attempt + 1, exc)
    raise RuntimeError(f"Could not download {url}")


def download(data_dir: Path) -> None:
    """Fetch the question file and every PDF it references into data_dir."""
    (data_dir / "pdfs").mkdir(parents=True, exist_ok=True)
    _fetch(f"{RAW}/data/{QUESTIONS_FILE}", data_dir / QUESTIONS_FILE)
    docs = sorted({q.doc_name for q in load_questions(data_dir)})
    with ThreadPoolExecutor(8) as pool:
        list(
            pool.map(lambda d: _fetch(f"{RAW}/pdfs/{d}.pdf", data_dir / "pdfs" / f"{d}.pdf"), docs)
        )
    print(f"{len(docs)} PDFs in {data_dir / 'pdfs'}")


def load_questions(data_dir: Path) -> list[Question]:
    questions = []
    with open(data_dir / QUESTIONS_FILE) as f:
        for line in f:
            row = json.loads(line)
            questions.append(
                Question(
                    id=row["financebench_id"],
                    company=row["company"],
                    doc_name=row["doc_name"],
                    question=row["question"],
                    answer=row["answer"],
                    question_type=row["question_type"],
                    evidence_pages=frozenset(e["evidence_page_num"] for e in row["evidence"]),
                )
            )
    return questions


def split_by_company(questions: list[Question], seed: int = 0) -> dict[str, str]:
    """Map each company to 'tune' or 'heldout', putting about half the questions in each.

    Splitting by company keeps one company's filings from appearing on both sides.
    """
    counts = Counter(q.company for q in questions)
    companies = sorted(counts)
    random.Random(seed).shuffle(companies)
    split, heldout_n = {}, 0
    for company in companies:
        if heldout_n < len(questions) / 2:
            split[company] = "heldout"
            heldout_n += counts[company]
        else:
            split[company] = "tune"
    return split
