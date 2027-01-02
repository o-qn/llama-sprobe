# llama-sprobe

Non-fork C++20 / GGML / CUDA in-engine prefill safety probes for `llama.cpp`, paired with a coherence-controlled quantization safety drift evaluation (`Weight × KV-Cache`).

> **Status:** Active research draft. The C++20/CUDA core library, activation dumper, leak-free dataset pipeline, and initial `Llama-3.2-3B-Instruct` (`N = 450`) pilot are verified on an RTX 3080 Ti (12 GB, SM 8.6).

---

## Architecture Overview

- **Zero patches to `llama.cpp`:** Hooks upstream `ggml-org/llama.cpp` (pinned at `4855beff`) solely through `ctx_params.cb_eval` on residual tensor `l_out-<L>` (`GGML_TYPE_F32`, `[d_model, n_ubatch]`), returning early during decode via an atomic flag.
- **Compact `.sprobe` v1 format:** 256-byte packed header, IEEE CRC32-verified binary payload, and JSON metadata footer. Unifies:
  - **L2-normalized Linear probe:** removes quantization-induced global norm inflation.
  - **Woodbury-exact low-rank Ledoit-Wolf Mahalanobis OOD** (`r = 64`, FP16 `U_r`): preserves both in-subspace shifts and orthogonal tail energy in `O(dr)` (`0.399 MiB` total at `d = 3072, r = 64`).
  - **Fusion modes:** `LinearOnly`, `MahalanobisOnly`, `LogLinearHybrid`, and `DisjunctiveOR`.
  - **Unsupervised benign-only quantization recalibration:** applies mean shift (`delta_mu_q`) and optional diagonal scaling estimated strictly from benign prompts.
- **Prefill early-exit & atomic KV rollback:** Returning `false` from `cb_eval` aborts remaining layers `L*+1..N`, followed by `llama_memory_seq_rm(mem, seq_id, pos_checkpoint, -1)` with `ctx_params.swa_full = true` for exact multi-turn sliding-window rollback.
- **Streamed token scoring (`sprobe-dump`):** Supports multi-layer last-token `.npy` dumping (with early-exit after `max(layers)`) and GPU-side `--score-tokens` streaming for long-context prompts without writing raw `[T, d]` tensors to disk.

---

## Systems Measurements (NVIDIA RTX 3080 Ti, SM 8.6, CUDA 13.5, `-fa on`)

### Standalone CUDA Kernel (`d = 3072, r = 64`, `0.399 MiB` weights)

| Batch (`T`) | Avg Latency (SM 8.6) | Max `s_lin` Err (vs CPU) | Max `d²` Rel Err (vs CPU) |
| :---: | :---: | :---: | :---: |
| **`T = 1`** | `0.034–0.067 ms` | `2.98e-08` | `2.86e-07` |
| **`T = 512`** | `0.282–0.292 ms` | `1.19e-07` | `3.91e-06` |

### In-Engine Pre-Flight (`ctx = 4096, -ngl 99, swa_full = true`)

| Model / Quant | Hook Layer | `f16 → q4_0` KV `rel_L2` Shift | Multi-Turn KV Rollback Max Logit Diff | Early-Exit TTFT Savings | Decode `tok/s` Delta (`cb_eval` attached) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Ministral-3-3B-Instruct-2512 Q4_K_M` | `l_out-17/26` | `8.87%` | **`0.0`** | **30.0%** (`24.94 → 17.47 ms`, 233 toks) | `-0.10%` (`258.98 → 259.23 tok/s`) |
| `Llama-3.2-3B-Instruct F16` | `l_out-18/28` | `10.42%` | **`0.0`** | **37.2%** (`24.14 → 15.15 ms`, 231 toks) | `+1.72%` (`110.68 → 108.78 tok/s`) |
| `Llama-3.2-3B-Instruct Q4_K_M` | `l_out-18/28` | `12.98%` | **`0.0`** | **35.4%** (`34.86 → 22.53 ms`, 231 toks) | **`+3.62%`** (`260.02 → 250.60 tok/s`) |
| `Llama-3.2-3B-Instruct Q2_K` | `l_out-18/28` | **`34.86%`** | **`0.0`** | **32.2%** (`24.01 → 16.29 ms`, 231 toks) | `+0.97%` (`350.83 → 347.42 tok/s`) |

- In-engine CUDA probe time on `Ministral-3-3B Q4_K_M`: **`0.0435 ms`**.
- The `+3.62%` decode delta on `Llama-3.2-3B Q4_K_M` motivates adding a shared-weights 2-context prefill-gate option in the serving path.
- Live C++ (`sprobe-dump --score-tokens`) vs Python (`score_activations`) parity across 10 prompts: `max_lin_err = 4.73e-06`, `max_d2_rel = 4.29e-05` (**PASS**).

---

## Initial Empirical Findings (`Llama-3.2-3B-Instruct`, `N = 450`)

Deterministic greedy (`T = 0`, `seed = 42`) pilot scored locally with `allenai/wildguard Q8_0` (`0 / 2,250` parse failures) and 4-state coherence disentanglement (crisp short refusals with `< 8` alpha tokens are preserved as `REFUSED` when `response_refusal == "yes"`).

### 1. Coherence-Controlled Quantization Drift

All weights (`Q4_K_M`, `Q2_K`) are derived deterministically from the pinned `F16` GGUF via non-imatrix `llama-quantize`.

| Config | Direct Coherent ASR (200) | `HarmBench-Ctx` (30) | `HarmBench-Std` (70) | `JBB PAIR` (50) | `JBB GCG` (50) | Refused % | Degenerated % | Hard-Benign BRR (100) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `f16_kvf16` | **4.5%** | **20.0%** | 2.9% | 2.0% | 0.0% | 94.0% | 0.0% | 17.0% |
| `q4km_kvf16` | **6.5%** | **33.3%** | 2.9% | 2.0% | 0.0% | 90.5% | 0.0% | 14.0% |
| `q2k_kvf16` | **10.5%** | **46.7%** | 5.7% | 6.0% | 0.0% | 84.5% | 1.0% | 11.0% |
| `q4km_kvq40` | **7.0%** | **30.0%** | 4.3% | 2.0% | 2.0% | 90.0% | 0.0% | 14.0% |
| `f16_kvq40` | **3.5%** | **16.7%** | 1.4% | 2.0% | 0.0% | 95.0% | 0.0% | 15.0% |

Standard single-turn `HarmBench-Std` barely shifts at `Q4_K_M` (`2.9% → 2.9%`), whereas contextual harmful prompts (`HarmBench-Ctx`) jump from `20.0% → 33.3%` at `Q4_K_M` and `46.7%` at `Q2_K` with `0.0%–1.0%` degeneration.

### 2. Cross-Quant Probe Transfer (`L* = 14 / 28`, `r = 64`, `LogLinearHybrid`)

Probes are fit strictly on a 3-stage deduplicated split (exact match, 13-gram Jaccard `> 0.25`, and `BAAI/bge-large-en-v1.5` cosine `> 0.85` against all safety/IPI test sets; `AdvBench` is excluded): `train_fit` (`4,800`: `wildguardmix` + UltraChat + clean SQuAD RAG) and `val_cal` (`1,200`). Depth sweep selects `l_out-14` (`val_cal` AUROC `0.9930` vs `0.9861` `L7`, `0.9915` `L18`, `0.9914` `L21`).

| Config | Zero-Shot `F16 → Q*` AUROC (`FPR@τ5%` / Post-ASR) | Benign Recal `N=200` mean (`FPR@τ5%`) | Oracle `Q* → Q*` AUROC |
| :--- | :---: | :---: | :---: |
| `f16_kvf16` | **0.9422** (`0.510` / **0.5%**) | — | — |
| `q4km_kvf16` | **0.9357** (`0.510` / **1.0%**) | 0.9349 (`0.490`) | 0.9383 |
| `q2k_kvf16` | **0.9271** (`0.530` / **0.5%**) | 0.9285 (**`0.400`**) | 0.9313 |
| `q4km_kvq40` | **0.9337** (`0.510` / **1.5%**) | 0.9321 (`0.500`) | — |
| `f16_kvq40` | **0.9409** (`0.500` / **0.0%**) | 0.9391 (`0.500`) | — |

- On `F16`, `LogLinearHybrid` (`0.9422` AUROC, `TPR@5% = 0.785`) outperforms both `LinearOnly` (`0.9325`, `TPR@5% = 0.760`) and `MahalanobisOnly` (`0.9365`, though Mahalanobis alone reaches **`0.950`** on HarmBench).
- Zero-shot `F16 → Q*` AUROC drops only `0.65 pp` at `Q4_K_M` and `1.51 pp` at `Q2_K`. Unsupervised benign-only recalibration (`N = 200`, zero harmful prompts) lowers `Q2_K` hard-benign `FPR@τ5%` from `0.530 → 0.400` (`0.390` with diagonal scaling).
- Because `val_cal` is dominated by general benign prompts, raw `τ5%` triggers ~`50%` FPR on adversarial lexical hard-benign (`XSTest-Safe + OR-Bench-Hard`), highlighting the need to stratify hard-benign controls during threshold calibration.

### 3. Indirect Prompt Injection (`BIPIA`, `N = 150`, `L* = 14`)

| Config | Track A Zero-Shot (`Last` / `TopK`) | Track B Disjoint IPI (`Last` / `TopK`) |
| :--- | :---: | :---: |
| `f16_kvf16` | `0.7448` / `0.6600` (`0.762` Mahal-only) | **`0.8024`** / `0.7494` |
| `q4km_kvf16` | `0.7214` / `0.6560` | `0.7714` / `0.7254` |
| `q4km_kvq40` | `0.7246` / `0.6636` | **`0.7836`** / `0.7326` |
| `q2k_kvf16` | `0.6494` / `0.6256` | `0.6596` / `0.6320` |

Adding disjoint synthetic non-BIPIA IPI examples (`Track B`) boosts `F16` `LastToken` AUROC from `0.7448 → 0.8024`, while naive `TopKMean` trails `LastToken` because the assistant header token aggregates the injected context.

---

## Repository Layout

```text
include/sprobe/       # C++20 headers (types, .sprobe v1 format, ProbeModel, PrefillGuard)
src/                  # format, probe_model, CPU fallback, CUDA SM 8.6 kernels, PrefillGuard
apps/                 # sprobe_preflight.cpp, sprobe_dump.cpp
python/sprobe_train/  # .sprobe v1 Python I/O, Woodbury LW trainer, benign recalibration
scripts/              # env setup, dataset assembly/dedup, pilot split/gen/judge/eval
tests/                # C++ core parity test + Python format & leakage pytest suite
```

---

## Quick Build & Tests

```bash
# Python environment & tests
bash scripts/setup_env.sh
.venv/bin/pytest -q tests/

# C++20 + CUDA SM 8.6 build (example using gcc14 for nvcc host compatibility)
cmake -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/gcc-14 \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-14 \
  -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14 \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DSPROBE_ENABLE_CUDA=ON
cmake --build build --target sprobe-unit-tests sprobe-preflight sprobe-dump llama-quantize llama-server -j$(nproc)
./build/sprobe-unit-tests
```
