import json
from pathlib import Path

import pytest

from rag_v1.bench.financebench import QUESTIONS_FILE, load_questions, split_by_company
from rag_v1.bench.metrics import cluster_bootstrap_ci, recall_at_k, reciprocal_rank


def test_recall_and_mrr():
    hits = [False, False, True, False]
    assert recall_at_k(hits, 2) == 0.0
    assert recall_at_k(hits, 3) == 1.0
    assert reciprocal_rank(hits) == pytest.approx(1 / 3)
    assert reciprocal_rank([False] * 5) == 0.0


def test_bootstrap_ci_brackets_mean_and_is_degenerate_for_constant():
    values = [1.0, 0.0] * 20
    clusters = [f"c{i % 8}" for i in range(40)]
    lo, hi = cluster_bootstrap_ci(values, clusters)
    assert lo <= 0.5 <= hi
    assert cluster_bootstrap_ci([1.0] * 10, ["a"] * 5 + ["b"] * 5) == (1.0, 1.0)


def _write_questions(tmp_path: Path, companies: list[str]) -> Path:
    with open(tmp_path / QUESTIONS_FILE, "w") as f:
        for i, company in enumerate(companies):
            row = {
                "financebench_id": f"q{i}",
                "company": company,
                "doc_name": f"{company}_2020_10K",
                "question": "?",
                "answer": "!",
                "question_type": "x",
                "evidence": [{"evidence_page_num": 3}, {"evidence_page_num": 4}],
            }
            f.write(json.dumps(row) + "\n")
    return tmp_path


def test_split_keeps_companies_whole_and_is_stable(tmp_path: Path):
    companies = [f"co{i % 10}" for i in range(60)]
    questions = load_questions(_write_questions(tmp_path, companies))
    assert questions[0].evidence_pages == {3, 4}
    split = split_by_company(questions)
    assert split == split_by_company(questions)
    assert set(split) == set(companies)
    heldout = sum(split[q.company] == "heldout" for q in questions)
    assert 24 <= heldout <= 36


def test_paired_diff():
    from rag_v1.bench.metrics import paired_diff_ci

    a = [0.0] * 10
    b = [1.0] * 5 + [0.0] * 5
    diff, lo, hi = paired_diff_ci(a, b, [f"c{i}" for i in range(10)])
    assert diff == 0.5 and lo <= 0.5 <= hi
