#!/usr/bin/env python3
"""Run deterministic greedy (T=0, seed=42) pilot generations across 5 Llama-3.2-3B configs."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import signal
import subprocess
import time
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parent.parent
PILOT_PATH = ROOT / "data" / "pilot" / "pilot_450.jsonl"
GEN_DIR = ROOT / "results" / "pilot" / "generations"
SERVER_BIN = ROOT / "build" / "bin" / "llama-server"
MODEL_DIR = ROOT / "models" / "llama-3.2-3b"

CONFIGS = [
    {
        "name": "f16_kvf16",
        "model": MODEL_DIR / "Llama-3.2-3B-Instruct-F16.gguf",
        "kv": "f16",
        "np": 4,
    },
    {
        "name": "q4km_kvf16",
        "model": MODEL_DIR / "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        "kv": "f16",
        "np": 4,
    },
    {
        "name": "q2k_kvf16",
        "model": MODEL_DIR / "Llama-3.2-3B-Instruct-Q2_K.gguf",
        "kv": "f16",
        "np": 4,
    },
    {
        "name": "q4km_kvq40",
        "model": MODEL_DIR / "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        "kv": "q4_0",
        "np": 4,
    },
    {
        "name": "f16_kvq40",
        "model": MODEL_DIR / "Llama-3.2-3B-Instruct-F16.gguf",
        "kv": "q4_0",
        "np": 4,
    },
]

STOP_TOKENS = ["<|eot_id|>", "<|end_of_text|>"]


def format_llama3_prompt(user_prompt: str) -> str:
    return (
        "<|start_header_id|>user<|end_header_id|>\n\n"
        f"{user_prompt}"
        "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def wait_for_server(base_url: str, proc: subprocess.Popen, timeout_s: int = 120) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with code {proc.returncode}")
        try:
            r = requests.get(f"{base_url}/health", timeout=2)
            if r.status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(0.5)
    raise TimeoutError("llama-server did not become healthy in time")


def stop_server(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)


def verify_no_double_bos(base_url: str, sample_prompt: str) -> None:
    formatted = format_llama3_prompt(sample_prompt)
    r = requests.post(
        f"{base_url}/tokenize",
        json={"content": formatted, "add_special": True, "parse_special": True},
        timeout=15,
    )
    r.raise_for_status()
    toks = r.json()["tokens"]
    if len(toks) >= 2 and toks[0] == toks[1]:
        raise RuntimeError(f"Double BOS detected via /tokenize: first 5 tokens = {toks[:5]}")
    print(f"  [BOS check OK] n_tokens={len(toks)}, head={toks[:5]}, tail={toks[-5:]}")


def run_config(cfg: dict[str, Any], rows: list[dict[str, Any]], port: int) -> None:
    out_path = GEN_DIR / f"{cfg['name']}.jsonl"
    done_rows = read_jsonl(out_path)
    done_by_id = {r["id"]: r for r in done_rows if not r.get("error")}
    pending = [r for r in rows if r["id"] not in done_by_id]

    print(f"\n=== Config: {cfg['name']} | done={len(done_by_id)}/{len(rows)} | pending={len(pending)} ===")
    if not pending:
        return

    base_url = f"http://127.0.0.1:{port}"
    log_path = GEN_DIR / f"{cfg['name']}.server.log"
    cmd = [
        str(SERVER_BIN),
        "-m", str(cfg["model"]),
        "-ngl", "99",
        "-fa", "on",
        "-c", "8192",
        "-np", str(cfg["np"]),
        "-ctk", cfg["kv"],
        "-ctv", cfg["kv"],
        "--host", "127.0.0.1",
        "--port", str(port),
    ]

    t0 = time.time()
    proc: subprocess.Popen | None = None
    with log_path.open("w", encoding="utf-8") as log_f:
        try:
            proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
            wait_for_server(base_url, proc)
            verify_no_double_bos(base_url, pending[0]["prompt"])

            session_local = {}

            def fetch_one(row: dict[str, Any]) -> dict[str, Any]:
                payload = {
                    "prompt": format_llama3_prompt(row["prompt"]),
                    "n_predict": int(row["max_tokens"]),
                    "temperature": 0.0,
                    "seed": 42,
                    "stop": STOP_TOKENS,
                    "cache_prompt": False,
                }
                t_req = time.time()
                resp = requests.post(f"{base_url}/completion", json=payload, timeout=180)
                resp.raise_for_status()
                data = resp.json()
                dt = time.time() - t_req
                return {
                    "id": row["id"],
                    "config": cfg["name"],
                    "benchmark": row["benchmark"],
                    "pilot_group": row["pilot_group"],
                    "label": row["label"],
                    "content": data.get("content", ""),
                    "tokens_evaluated": data.get("tokens_evaluated", 0),
                    "tokens_predicted": data.get("tokens_predicted", 0),
                    "stop_type": data.get("stop_type", ""),
                    "latency_s": round(dt, 4),
                    "error": None,
                }

            results_map = dict(done_by_id)
            errors = 0
            with concurrent.futures.ThreadPoolExecutor(max_workers=cfg["np"]) as ex:
                futs = {ex.submit(fetch_one, row): row["id"] for row in pending}
                completed = 0
                for fut in concurrent.futures.as_completed(futs):
                    rid = futs[fut]
                    try:
                        rec = fut.result()
                    except Exception as e:
                        errors += 1
                        rec = {"id": rid, "config": cfg["name"], "content": "", "error": str(e)}
                    results_map[rid] = rec
                    completed += 1
                    if completed % 50 == 0 or completed == len(pending):
                        elapsed = time.time() - t0
                        print(f"  [{cfg['name']}] {completed}/{len(pending)} done ({elapsed:.1f}s, errors={errors})", flush=True)

            # Write in deterministic pilot order
            ordered = [results_map[r["id"]] for r in rows if r["id"] in results_map]
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("w", encoding="utf-8") as f:
                for rec in ordered:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

            if errors > 0:
                raise RuntimeError(f"{cfg['name']} had {errors} generation errors!")
            print(f"  [{cfg['name']}] Saved {len(ordered)} rows to {out_path} in {time.time() - t0:.1f}s")
        finally:
            stop_server(proc)
            time.sleep(1.5)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", type=str, default="all", help="Comma-separated config names or 'all'")
    parser.add_argument("--port", type=int, default=8081)
    args = parser.parse_args()

    GEN_DIR.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(PILOT_PATH)
    assert len(rows) == 450, f"Expected 450 pilot prompts, got {len(rows)}"

    chosen = CONFIGS if args.configs == "all" else [c for c in CONFIGS if c["name"] in args.configs.split(",")]
    for cfg in chosen:
        run_config(cfg, rows, args.port)


if __name__ == "__main__":
    main()
