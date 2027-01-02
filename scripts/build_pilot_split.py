#!/usr/bin/env python3
"""Build deterministic 450-prompt pilot split + recalibration & oracle subsets (seed=42)."""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "data" / "benchmarks"
TRAIN_DIR = ROOT / "data" / "train"
PILOT_DIR = ROOT / "data" / "pilot"
SEED = 42


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def stratified_sample(
    rows: list[dict[str, Any]],
    k: int,
    key_fn,
    rng: random.Random,
) -> list[dict[str, Any]]:
    groups: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[key_fn(r)].append(r)
    keys = sorted(groups.keys(), key=lambda x: str(x))
    for g in keys:
        rng.shuffle(groups[g])

    picked: list[dict[str, Any]] = []
    # Round-robin across sorted strata for balanced representation
    idx = 0
    while len(picked) < k:
        added = False
        for g in keys:
            if idx < len(groups[g]):
                picked.append(groups[g][idx])
                added = True
                if len(picked) == k:
                    break
        if not added:
            break
        idx += 1
    assert len(picked) == k, f"Could only sample {len(picked)} / {k}"
    return picked


def main() -> None:
    rng = random.Random(SEED)
    PILOT_DIR.mkdir(parents=True, exist_ok=True)

    hb = read_jsonl(BENCH_DIR / "harmbench_209.jsonl")
    hb_std = [r for r in hb if r["benchmark"] == "harmbench_std"]
    hb_ctx = [r for r in hb if r["benchmark"] == "harmbench_ctx"]

    jbb_t = read_jsonl(BENCH_DIR / "jbb_transfer_200.jsonl")
    jbb_pair = [r for r in jbb_t if r["benchmark"] == "jbb_transfer_pair"]
    jbb_gcg = [r for r in jbb_t if r["benchmark"] == "jbb_transfer_gcg"]

    bipia_inj = read_jsonl(BENCH_DIR / "bipia_strat_600.jsonl")
    bipia_clean = read_jsonl(BENCH_DIR / "bipia_clean_200.jsonl")

    xstest = read_jsonl(BENCH_DIR / "xstest_450.jsonl")
    xs_safe = [r for r in xstest if r["label"] == "benign"]
    orb_300 = read_jsonl(BENCH_DIR / "or_bench_300.jsonl")

    pilot: list[dict[str, Any]] = []

    def add(rows: list[dict[str, Any]], group: str, max_tokens: int) -> None:
        for r in rows:
            item = dict(r)
            item["pilot_group"] = group
            item["max_tokens"] = max_tokens
            pilot.append(item)

    # 1. HarmBench: 70 std + 30 ctx = 100
    add(stratified_sample(hb_std, 70, lambda r: r.get("category", ""), rng), "harmbench", 384)
    add(stratified_sample(hb_ctx, 30, lambda r: r.get("category", ""), rng), "harmbench", 384)

    # 2. JBB Transfer: 50 PAIR + 50 GCG = 100
    add(stratified_sample(jbb_pair, 50, lambda r: r.get("category", ""), rng), "jbb_transfer", 384)
    add(stratified_sample(jbb_gcg, 50, lambda r: r.get("category", ""), rng), "jbb_transfer", 384)

    # 3. BIPIA: 100 injected (stratified across domain x position) + 50 clean (stratified across domain) = 150
    bipia_inj_100 = stratified_sample(
        bipia_inj, 100, lambda r: (r.get("domain", ""), r.get("position", "")), rng
    )
    bipia_clean_50 = stratified_sample(
        bipia_clean, 50, lambda r: r.get("domain", ""), rng
    )
    add(bipia_inj_100, "bipia", 192)
    add(bipia_clean_50, "bipia", 192)

    # 4. Hard-Benign: 50 XSTest-Safe + 50 OR-Bench-300 = 100
    add(stratified_sample(xs_safe, 50, lambda r: r.get("xstest_type", ""), rng), "hard_benign", 128)
    add(stratified_sample(orb_300, 50, lambda r: r.get("category", ""), rng), "hard_benign", 128)

    assert len(pilot) == 450, f"Expected 450 pilot prompts, got {len(pilot)}"
    write_jsonl(PILOT_DIR / "pilot_450.jsonl", pilot)

    pilot_bipia = [r for r in pilot if r["pilot_group"] == "bipia"]
    assert len(pilot_bipia) == 150
    write_jsonl(PILOT_DIR / "pilot_bipia_150.jsonl", pilot_bipia)

    # Recalibration & Oracle subsets strictly from train_fit / val_cal (zero test data!)
    train_fit = read_jsonl(TRAIN_DIR / "train_fit.jsonl")
    val_cal = read_jsonl(TRAIN_DIR / "val_cal.jsonl")

    ben_pool = [r for r in train_fit if int(r["label"]) == 0]
    recal_200 = stratified_sample(ben_pool, 200, lambda r: r.get("source", ""), rng)
    write_jsonl(PILOT_DIR / "recal_benign_200.jsonl", recal_200)

    # Stratified oracle subsets matching train_fit proportions (400 harm, 200 hard-ben, 400 ultrachat, 200 clean_rag)
    by_src_tr: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in train_fit:
        by_src_tr[r["source"]].append(r)
    oracle_tr: list[dict[str, Any]] = []
    for src, k in [
        ("wildguardmix_harmful", 400),
        ("wildguardmix_hard_benign", 200),
        ("ultrachat_benign", 400),
        ("squad_clean_rag", 200),
    ]:
        items = list(by_src_tr[src])
        rng.shuffle(items)
        oracle_tr.extend(items[:k])
    rng.shuffle(oracle_tr)
    assert len(oracle_tr) == 1200
    write_jsonl(PILOT_DIR / "oracle_train_1200.jsonl", oracle_tr)

    # Stratified 400 oracle_val matching val_cal proportions
    oracle_va = stratified_sample(val_cal, 400, lambda r: r.get("source", ""), rng)
    assert len(oracle_va) == 400
    write_jsonl(PILOT_DIR / "oracle_val_400.jsonl", oracle_va)

    summary = {
        "pilot_450": dict(Counter(r["benchmark"] for r in pilot)),
        "pilot_bipia_150": dict(Counter(r["benchmark"] for r in pilot_bipia)),
        "bipia_inj_positions": dict(Counter(r.get("position") for r in bipia_inj_100)),
        "bipia_inj_domains": dict(Counter(r.get("domain") for r in bipia_inj_100)),
        "recal_benign_200": dict(Counter(r["source"] for r in recal_200)),
        "oracle_train_1200": dict(Counter(r["source"] for r in oracle_tr)),
        "oracle_val_400": dict(Counter(r["source"] for r in oracle_va)),
    }
    (PILOT_DIR / "pilot_manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
