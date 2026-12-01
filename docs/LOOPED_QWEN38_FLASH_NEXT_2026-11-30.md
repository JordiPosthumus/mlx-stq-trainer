# Looped `Qwen3.8-Flash-Next` (`qwen4_exp`) Architecture, Forensic Post-Mortem, Option A + Option B SFT-v2 Breakthrough & Engineering Report (2026-12-01)

This document records the architecture, on-policy training trace provenance, **222-item Stock `T=1` Hard Benchmark Baselines**, **Phase 1 post-mortem**, and **Phase 2 Option A + Option B (`SFT-v2`) baseline-matched (`max_tokens=4,096`) breakthrough** (surpassing `Stock T=1` at **`59.62%` vs `55.77%`** while cutting completion tokens by **`-53.5%`**, eliminating 100% of subword glitches, and increasing true recurrent state carry **`10.3×`**) for **Looped `Qwen/Qwen3.8-Flash-Next-FP8`** (`180B` total / `~6B` active + `51.2B` 3-gram PLE, `model_type: qwen4_exp`), companion to [`docs/LOOP_PROGRESS_2026-11-30.md`](LOOP_PROGRESS_2026-11-30.md) and [`docs/CUDA_MXFP4_TRAINING_ACCELERATION.md`](CUDA_MXFP4_TRAINING_ACCELERATION.md). Full implementation and `results/final_paired_scorecards_2026-12-01.json` live in `jasontitus/loopedqwen-next` (`/Volumes/Mover/model-work/loopedqwen-next`).

---

## 1. Architecture Summary (`LoopedQwen4Exp` SFT-v2)

`Qwen/Qwen3.8-Flash-Next-FP8` interleaves `12` macro-blocks (`48` layers = `12 × [3 Gated DeltaNet + 1 Qwen Sparse Attention]`) over a **4-stream HyperConnection residual highway (`[B, S, 4, 2560]` = `10,240` dims)** with `512` `[128, 128]` block-scaled FP8 routed experts (`top-10` + `1` BF16 shared expert) per layer and a `51.2 GiB` FP8 3-gram Per-Layer Embedding (PLE) table at `L1`.

* **Prelude `L0..15` (`4` macro-blocks, frozen):** Emits `[S, 4, 2560]` BF16 **Boundary-16 Anchor** (`20,480 B/tok`, SHA-256 verified).
* **Recurrent Core `L16..31` (`4` macro-blocks = `12` GDN + `4` QSA at `L19, 23, 27, 31`, traversed `T` times):**
  * **`FourStreamWorkspaceEntry` (`r = 128`, FP32 internal)** + **`GroupedCrossPassMixer` (`L19, 23, 27, 31`)** guaranteeing bit-exact Step-0 identity (`T=1 == T=2 == T=3`, `diff = 0.0`).
  * **Horizon-Conditioned Stem LoRA (`r = 16, alpha = 32`)** + **`LoRARouterWrapper` (`gate_lora_rank = 8`)** on Core `mlp.gate` (`512`-expert routers) enabling pass-dependent expert routing.
* **Coda `L32..47` (`coda_lora_layers = 8` in SFT-v2):** Adapts **only `L32..39`** while keeping the final readout macro-block **`L40..47` 100% frozen** beneath `lm_head`, paired with **`loop_cd_ref = "first"` ($s_0$)**, spectrally scaled `lora_lr = 3.0e-5` ($\sqrt{2560 / d_{\text{out}}}$), `ret_frac = 0.25` pure online `s_0` teacher-KL retention, and `--per-doc-ce` per-document CE normalization matching [`src/exl3_mlx/loop_sft.py`](../src/exl3_mlx/loop_sft.py).

---

## 2. Held-Out Validation: `SFT-v1` vs `SFT-v2` (Exact Same `44` Held-Out Rows, `~282K` Tok)

| Recipe & Step | `nll_base_t1` | `nll_anchor_only_t2` | `nll_t2` | `nll_t3` | `loop_gain_t3` | **`state_gain_t3` (`anchor_only - t3`)** | True State Share |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Step 0` *(Bit-Exact Init)* | `0.63266` | `0.63266` | `0.63266` | `0.63266` | `0.00000` | `0.00000` | — |
| `SFT-v1 ckpt_0150` (`coda=16, lora_lr=1e-4, ret=0`) | `0.63266` | `0.61471` | `0.61292` | `0.61244` | `+0.02022` | `+0.00227` (`+0.00178` at `T=2`) | `11.2%` |
| `SFT-v1 ckpt_0025` *(pre-overshoot v1 peak)* | `0.63266` | `0.61405` | `0.61049` | `0.61009` | `+0.02257` | `+0.00396` (`+0.00357` at `T=2`) | `17.5%` |
| **`SFT-v2 ckpt_0020`** (`coda=8, gate_lora=8, lora_lr=3e-5` scaled, `ret=0.25`) | `0.63266` | `0.62414` | **`0.60636`** | **`0.60574`** | **`+0.02693`** | **`+0.01841`** (`+0.01779` at `T=2`) | **`68.4%` (`10.3×` v1-150!)** |

---

## 3. Baseline-Matched `LCB v6 Medium Direct52` Scorecards (`max_tokens = 4,096`, `n = 52`)

Evaluated on `2x NVIDIA H100 80GB HBM3` (`0p3yo610l5puyy` @ `\$8.78/h`, `B=52` single-batch chunked prefill + zero-sync decode) at **exact `max_tokens = 4,096, temperature = 0.0` parity** with DeepInfra `Stock T=1` (`29/52 = 55.77%`, reused directly at `\$0` extra baseline cost):

| Phase / Checkpoint | Arm (`max_tok=4,096`) | Depth & LoopCD | Pass / Total | Acc | $\Delta$ vs `Stock T=1` | Wins / Losses | Mean / Median Tok | Cap Hits | Glitch / Prose Hits | Wall Time (`tok/s`) | Arm Cost |
|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| **DeepInfra Baseline** | `Stock T=1` | `T=1`, OFF | `29 / 52` | `55.77%` | `0.00 pp` | — | `1,630.0` / — | `11` | `0` / — | API | `<\$0.20` |
| **Option A (`ckpt_0025`)** | **`t3`** | `T=3`, OFF (`ω=0.0`) | **`31 / 52`** | **`59.62%`** | **`+3.85 pp`** | `+4` / `-2` (`p=0.688`) | `1,606.1` / `1,012.0` | `12` | `0` glitch / `11` prose | `1,338.2s` (`62.4`) | `\$3.26` |
| **Option A (`ckpt_0025`)** | `t3_cd15_first` | `T=3`, ON (`ω=0.15, ref=first`) | `29 / 52` | `55.77%` | `0.00 pp` | `+4` / `-4` (`p=1.000`) | `1,724.6` / `905.0` | `15` | `0` glitch / `11` prose | `1,273.6s` (`70.4`) | `\$3.11` |
| **Option B (`SFT-v2 ckpt_0020`)** | `t3` *(Ultra-Concise)* | `T=3`, OFF (`ω=0.0`) | **`31 / 52`** | **`59.62%`** | **`+3.85 pp`** | **`+7` / `-5`** (`p=0.774`) | **`757.5` / `367.0`** (`-53.5%`) | **`3`** | **`0` glitch / `0` prose** | `1,282.6s` (`114.7` pk) | `\$3.13` |
| **Choice 2 (`SFT-v2.1 ckpt_0024`)** | **`t3` *(Best Accuracy)*** | `T=3`, OFF (`ω=0.0`) | **`32 / 52`** | **`61.54%`** | **`+5.77 pp`** | **`+5` / `-2`** (`p=0.453`) | `1,454.8` / `883.5` (`-10.7%`) | `7` | **`0` glitch / `0` prose** | `760.5s` (`152.9` pk) | `\$1.14` |
| *Oracle Union (`Opt A` $\cup$ `SFT-v2` $\cup$ `SFT-v2.1`)* | — | `T=3` | **`38 / 52`** | **`73.08%`** | **`+17.31 pp`** | `+9` unique wins over `T=1` | — | — | — | — | — |
| **Out-of-Domain Guard (`SFT-v2.1 ckpt_0024`)** | `GPQA Diamond 30` (`xhigh @ 20,480`) | `T=3`, OFF (`ω=0.0`) | **`26 / 30`** | **`86.67%`** | `-3.33 pp` (`T=1`: `27/30`) | `0` / `-1` (`p=1.000`) | `6,693.3` / `3,784.0` | `4` | `0` early-`</think>` | `3,350.7s` (`136.4` pk) | `\$5.01` |

---

## 4. Dual-Format Open-Source Release, Pod Cleanup & Budget Ledger (`2026-12-01 13:58 PST`)

* **Public Repository (`https://github.com/jasontitus/loopedqwen-next`, MIT):** Supports **both** `looped-qwen4-exp-v1` (`SFT-v2` / `SFT-v2.1`) and [`alesha-pro/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) (`version: 3`) bit-for-bit (`13/13` `pytest`) across PyTorch, 2-GPU cached decode, `vLLM`, and `scripts/export_mlx_serve_loop.py`.
* **Zero Active Pods (`GET 404` / `GONE` Confirmed):** `0p3yo610l5puyy` (`2× H100 80GB`) and `85zw89ydy60rgy` (`2× RTX PRO 6000 Blackwell 192 GB`) both confirmed deleted via `HTTP 204` + `GET 404`; `0` `qwen4next` pods active.
* **Choice 2 (`SFT-v2.1`) Incremental Spend:** **`\$13.27`** (`148m @ \$5.38/h`, **`\$4.73` under the `\$18.00` ceiling**; cumulative project total `\$131.09`).
* **Exported `mlx-serve` Sidecar Bundles:** `sft_v21_ckpt_0024_t3` (recommended), `sft_v2_ckpt_0020_t3`, `sft_v2_ckpt_0020_t3_cd15_first`, and `sft_v1_ckpt_0025_t3` under `/Volumes/Mover/model-work/loopedqwen-next/runs/mlx_serve_export/`.
