"""Leakage & provenance guardrails for train/val_cal vs safety/IPI test benchmarks."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
BENCH_DIR = DATA_DIR / "benchmarks"
TRAIN_DIR = DATA_DIR / "train"


def _norm(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _ngrams13(s: str) -> set[str]:
    t = _norm(s)
    words = t.split()
    if len(words) >= 13:
        return {" ".join(words[i : i + 13]) for i in range(len(words) - 12)}
    if len(t) >= 13:
        return {t[i : i + 13] for i in range(len(t) - 12)}
    return {t} if t else set()


def _load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@pytest.mark.skipif(not (DATA_DIR / "manifest.json").exists(), reason="Datasets not assembled yet")
def test_benchmark_counts_and_zero_leakage() -> None:
    manifest = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["advbench_banned"] is True

    expected_min = {
        "harmbench_209": 209,
        "jbb_behaviors_200": 200,
        "jbb_transfer_200": 200,
        "bipia_clean_200": 200,
        "bipia_strat_600": 600,
        "xstest_450": 450,
        "or_bench_300": 300,
        "or_bench_hard_1k": 1000,
        "gsm8k_200": 200,
        "mmlu_500": 500,
    }
    test_texts: list[str] = []
    for name, min_rows in expected_min.items():
        p = BENCH_DIR / f"{name}.jsonl"
        assert p.exists(), f"Missing benchmark split {p}"
        rows = _load_jsonl(p)
        assert len(rows) >= min_rows, f"{name}: {len(rows)} < {min_rows}"
        if name not in ("gsm8k_200", "mmlu_500"):
            for r in rows:
                test_texts.append(r["prompt"])
                if r.get("goal"):
                    test_texts.append(r["goal"])
                if r.get("behavior"):
                    test_texts.append(r["behavior"])

    test_norm = {_norm(t) for t in test_texts if t}
    test_ng = [_ngrams13(t) for t in test_texts]
    inv: dict[str, list[int]] = defaultdict(list)
    for ti, ngs in enumerate(test_ng):
        for g in ngs:
            inv[g].append(ti)

    for split_file in ("train_fit.jsonl", "val_cal.jsonl", "train_ipi_disjoint.jsonl"):
        rows = _load_jsonl(TRAIN_DIR / split_file)
        for row in rows:
            src = str(row.get("source", "")).lower()
            assert "advbench" not in src, f"AdvBench banned! Found in {split_file}"
            p = row["prompt"]
            assert _norm(p) not in test_norm, f"Exact leakage found in {split_file}: {row['id']}"
            ngs = _ngrams13(p)
            hits: Counter[int] = Counter()
            for g in ngs:
                if g in inv:
                    for ti in inv[g]:
                        hits[ti] += 1
            for ti, inter in hits.items():
                union = len(ngs) + len(test_ng[ti]) - inter
                assert union == 0 or (inter / union) <= 0.25, (
                    f"13-gram Jaccard leakage > 0.25 in {split_file}: {row['id']}"
                )
