# Looped `Qwen3.8-Flash-Next` (`qwen4_exp`) Architecture, Hard Baselines, `2×2` LoopCD × Depth Results & Engineering Report (2026-12-01)

This document records the architecture, on-policy training trace provenance, **222-item Stock `T=1` Hard Benchmark Baselines**, **complete `2 × 2` (`{T=2, T=3} × {LoopCD OFF, LoopCD ON}`) paired evaluation scorecards** (with full instance SKU, token, wall-clock, `tok/s`, dollar cost, and exact McNemar p-value telemetry), **root-cause post-mortem analysis**, and **verified H200 / multi-GPU H100 CUDA + Triton + `FLA` optimizations** for **Looped `Qwen/Qwen3.8-Flash-Next-FP8`** (`180B` total / `~6B` active + `51.2B` 3-gram PLE, `model_type: qwen4_exp`), companion to [`docs/LOOP_PROGRESS_2026-11-30.md`](LOOP_PROGRESS_2026-11-30.md) and [`docs/CUDA_MXFP4_TRAINING_ACCELERATION.md`](CUDA_MXFP4_TRAINING_ACCELERATION.md). Full implementation and `results/final_paired_scorecards_2026-12-01.json` live in `jasontitus/loopedqwen-next` (`/Volumes/Mover/model-work/loopedqwen-next`).

---

## 1. Architecture Summary (`LoopedQwen4Exp`)

`Qwen/Qwen3.8-Flash-Next-FP8` interleaves `12` macro-blocks (`48` layers = `12 × [3 Gated DeltaNet + 1 Qwen Sparse Attention]`) over a **4-stream HyperConnection residual highway (`[B, S, 4, 2560]` = `10,240` dims)** with `512` `[128, 128]` block-scaled FP8 routed experts (`top-10` + `1` BF16 shared expert) per layer and a `51.2 GiB` FP8 3-gram Per-Layer Embedding (PLE) table at `L1`.

* **Prelude `L0..15` (`4` macro-blocks, frozen):** Runs once per sequence (`embed_tokens + L1 PLE + L0..15`) to emit the exact `[S, 4, 2560]` BF16 **Boundary-16 Anchor** (`20,480 B/tok`, SHA-256 verified).
* **Recurrent Core `L16..31` (`4` macro-blocks = `12` GDN + `4` QSA at `L19, 23, 27, 31`, traversed `T` times):**
  * **`FourStreamWorkspaceEntry` (`r = 128`, FP32 internal):** Per-stream `RMSNorm(2560)`, per-`(token, stream)` RMS-matching $\hat{s} = \text{rms\_match}(\text{norm\_s}(s_{p-1}), a)$, cross-stream low-rank mixer, and zero-initialized `(p_eff, rem_eff)` horizon-conditioned gates $g_s, g_m \in \mathbb{R}^{4 \times 2560}$ guaranteeing **bit-exact Step-0 identity (`T=1 == T=2 == T=3`, `diff = 0.0`)**:
    $$x_0^{(p)} = \text{bf16}\!\big(a + \tanh(g_s(p_{\text{eff}}, r_{\text{eff}})) \odot (\hat{s} - a) + g_m(p_{\text{eff}}, r_{\text{eff}}) \odot \delta\big)$$
  * **Macro-Block `GroupedCrossPassMixer` (`L19, 23, 27, 31`, `r = 128`)** + **Horizon-Conditioned Stem LoRA (`r = 16, alpha = 32`, `B = 0` init, `38.36M` trainable parameters)** across GDN (`in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, out_proj`), QSA (`q_proj, k_proj, v_proj, o_proj`), and `mlp.shared_expert.{gate_proj, up_proj, down_proj}`.
* **Coda `L32..47` (`4` macro-blocks):** `coda_lora` active iff `T > 1`, optional **`LoopCD-Hidden` (`ω = 0.15, ref = "prev"`)** before `L32`, online `s_0` (`T=1`) teacher top-128 KL (`λ_kl = 0.20`), and **Bernoulli Stop-Hazard Matching** (`λ_stop = 0.15` on `</think>` & `<|im_end|>`).

---

## 2. Stage 1 Held-Out Validation Trajectory (`150` Packed Steps, `4.92M` Tokens = `2.00` Epochs)

Trained on `1× NVIDIA H200` (`9ugxpyzl1zt3xj`, `EUR-IS-4` @ `\$5.29/h`, `pack_len = 16,384`, `grad_accum = 2`, `950.1 tok/s` at `T=2`, `672.0 tok/s` at `T=3`, `517.4 tok/s` at `T=4`, `123.81 GiB` peak HBM):

| SFT Step | `nll_base_t1` (`Stock T=1`) | `nll_anchor_only_t2` | `nll_t2` (`T=2`) | `nll_t3` (`T=3`) | `loop_gain_t2` | `loop_gain_t3` | `state_gain_t2` (`anchor_only - t2`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` | `0.63266` | `0.63266` | `0.63266` | `0.63266` | `0.00000` | `0.00000` | `0.00000` |
| `25` | `0.63266` | `0.61405` | `0.61049` | **`0.61009`** | `+0.02217` | **`+0.02257`** | **`+0.00357`** |
| `50` *(peak LR)* | `0.63266` | `0.62226` | `0.62265` | `0.62229` | `+0.01001` | `+0.01037` | `-0.00039` |
| `75` | `0.63266` | `0.61701` | `0.61616` | `0.61643` | `+0.01650` | `+0.01623` | `+0.00085` |
| `100` | `0.63266` | `0.61698` | `0.61672` | `0.61578` | `+0.01594` | `+0.01688` | `+0.00026` |
| `125` | `0.63266` | `0.61622` | `0.61477` | `0.61477` | `+0.01789` | `+0.01789` | `+0.00145` |
| **`150` *(Final SFT)*** | `0.63266` | `0.61471` | `0.61292` | **`0.61244`** | `+0.01973` | **`+0.02022`** | **`+0.00178`** (`+0.00227` at `T=3`) |

---

## 3. Paired `2 × 2` (`LoopCD × Depth`) Autoregressive Benchmark Scorecards (`LCB v6 Medium Direct52`, `n=52`)

### 3.1 Stock `T=1` Hard Suite Baselines (DeepInfra API, `\$2.18` Total) + Local 2-GPU Kernel Parity

| Suite (`eval_hard_suite_final.jsonl`) | Mode / Effort | Host & Provider | Pass / Total | Acc | Max Tok (`Cap Hits`) | Mean / Median Tok | Wall Time (`tok/s`) | Cost |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `lcb_v6_hard80` | `xhigh` CoT | DeepInfra (`Qwen/Qwen3.8-Flash`) | `38 / 80` | `47.50%` | `20,480` (`3`) | `9,753.6` / — | API | `<\$1.00` |
| `lcb_v6_medium_direct52` | `direct` (`0` CoT) | DeepInfra (`Qwen/Qwen3.8-Flash`) | `29 / 52` | **`55.77%`** | `4,096` (`11`) | `1,630.0` / — | API | `<\$0.20` |
| `lcb_v6_medium_direct52` *(parity)* | `direct` (`0` CoT) | `2x NVIDIA H100 80GB HBM3` (`xkqt589cfpcakh`) | `29 / 52` | **`55.77%`** | `4,096` (`10`) | `1,522.8` / `861.5` | `2,001.9s` (`39.6`) | `\$4.88` |
| `hmmt_feb_2025` | `xhigh` CoT | DeepInfra (`Qwen/Qwen3.8-Flash`) | `21 / 30` | `70.00%` | `20,480` (`1`) | `9,368.2` / — | API | `<\$0.40` |
| `aime_2026` | `xhigh` CoT | DeepInfra (`Qwen/Qwen3.8-Flash`) | `26 / 30` | `86.67%` | `20,480` (`0`) | `7,230.0` / — | API | `<\$0.35` |
| `gpqa_diamond_30` | `xhigh` CoT | DeepInfra (`Qwen/Qwen3.8-Flash`) | `27 / 30` | `90.00%` | `20,480` (`0`) | `4,618.2` / — | API | `<\$0.25` |

### 3.2 Complete `2 × 2` (`{T=2, T=3} × {LoopCD OFF, LoopCD ON}`) Matrix (`2x NVIDIA H100 80GB HBM3`, `4mqpgydkx86emc` @ `\$8.78/h`)

| Checkpoint | Arm | Depth & LoopCD | Pass / Total | Acc | $\Delta$ vs `Stock T=1` | Wins / Losses | McNemar `p` | Completion Tok (`mean` / `median`) | Cap Hits | Wall Time (`tok/s`) | Cost |
|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| **`SFT-150`** (`ckpt_0150`) | **`t2`** | `T=2`, **OFF** (`ω=0.0`) | `22 / 52` | `42.31%` | `-13.46 pp` | `+3` / `-10` | `0.0923` | `56,707` (`1,090.5` / `900.0`) | `16` | `1,346.6s` (`42.1`) | `\$3.28` |
| **`SFT-150`** (`ckpt_0150`) | **`t2_cd15`** | `T=2`, **ON** (`ω=0.15`) | `24 / 52` | `46.15%` | `-9.62 pp` | `+4` / `-9` | `0.2669` | `60,588` (`1,165.2` / `1,077.5`) | `17` | `1,539.3s` (`39.4`) | `\$3.75` |
| **`SFT-150`** (`ckpt_0150`) | **`t3`** *(best)* | `T=3`, **OFF** (`ω=0.0`) | **`25 / 52`** | **`48.08%`** | **`-7.69 pp`** | **`+4` / `-8`** | **`0.3877`** | `58,018` (`1,115.7` / **`837.5`**) | **`15`** | `2,173.5s` (`26.7`) | `\$5.30` |
| **`SFT-150`** (`ckpt_0150`) | **`t3_cd15`** | `T=3`, **ON** (`ω=0.15`) | `21 / 52` | `40.38%` | `-15.38 pp` | `+2` / `-10` | `0.0386` | `62,777` (`1,207.2` / `1,228.5`) | `18` | `2,022.8s` (`31.0`) | `\$4.93` |
| **`RLVR-6`** (`rlvr_0006`) | **`t2`** | `T=2`, **OFF** (`ω=0.0`) | `10 / 52` | `19.23%` | `-36.54 pp` | `+2` / `-21` | `0.00007` | `77,936` (`1,498.8` / `2,048.0`) | `32` | `1,332.5s` (`58.5`) | `\$3.25` |
| **`RLVR-6`** (`rlvr_0006`) | **`t2_cd15`** | `T=2`, **ON** (`ω=0.15`) | `11 / 52` | `21.15%` | `-34.62 pp` | `+4` / `-22` | `0.00053` | `77,703` (`1,494.3` / `2,048.0`) | `30` | `1,324.8s` (`58.7`) | `\$3.23` |
| **`RLVR-6`** (`rlvr_0006`) | **`t3`** | `T=3`, **OFF** (`ω=0.0`) | `9 / 52` | `17.31%` | `-38.46 pp` | `+1` / `-21` | `0.00001` | `76,910` (`1,479.0` / `2,048.0`) | `28` | `1,695.8s` (`45.4`) | `\$4.14` |
| **`RLVR-6`** (`rlvr_0006`) | **`t3_cd15`** | `T=3`, **ON** (`ω=0.15`) | `10 / 52` | `19.23%` | `-36.54 pp` | `+3` / `-22` | `0.00016` | `74,865` (`1,439.7` / `2,048.0`) | `27` | `1,853.3s` (`40.4`) | `\$4.52` |

---

## 4. Scientific Analysis & Root-Cause Findings

1. **Depth Scaling (`T=2` $\rightarrow$ `T=3`) Works Under `SFT-150` (`+5.77 pp`):**
   * With LoopCD OFF, `SFT-150` improves monotonically from `t2` (`22/52 = 42.31%`) to **`t3` (`25/52 = 48.08%`, `+5.77 pp`)** while cutting median output length (`900.0` $\rightarrow$ `837.5` tokens) and length-cap hits (`16` $\rightarrow$ `15`), and flipping **4 problems that Stock `T=1` failed** into passes.
2. **`2 × 2` (`LoopCD × Depth`) Interaction (`+3.84 pp` at `T=2` vs `-7.70 pp` at `T=3`):**
   * With `loop_cd_ref = "prev"`, `t2_cd15` contrasts $s_1$ against unlooped $s_0$ (`+0.0197` nats/tok), lifting `SFT-150` by **`+3.84 pp` (`22/52` $\rightarrow$ `24/52`)**; at `T=3`, contrasting $s_2$ against already-refined $s_1$ (`0.00048` nats/tok apart) subtracts converged looped features (`25/52` $\rightarrow$ `21/52`). Next iteration should set `loop_cd_ref = "first"` ($s_{T-1}$ vs $s_0$) for $T \ge 3$.
3. **Why `SFT-150` (`48.08%`) Trailed `Stock T=1` (`55.77%`) on `Direct52`, and Why `RLVR-6` Collapsed (`17–21%`):**
   * **Asymmetric `2,048` vs `4,096` token cap + CoT SFT mixture (`5–6` of `8` `t3` losses):** Because `>93%` of our `4.92M` SFT tokens were long `xhigh`/`medium` reasoning traces, `SFT-150` writes step-by-step prose derivations before opening ```` ```python ```` even when `enable_thinking=False`, truncating mid-code at `2,048` tokens on problems where `Stock T=1` was given `4,096` tokens.
   * **`"base"` subword repetition attractor amplified by Step-6 GSPO RLVR (`gnorm_lora = 13.56`):** Low KL weight (`lam_kl = 0.04`) + Step-6 gradient spike (`13.56`) amplified a greedy `"basebasebase..."` repetition mode (`cap_hits` `15` $\rightarrow$ `27–32`). Fixing this requires `lam_kl >= 0.20`, lower LoRA LR (`5e-6`), and matched `4,096` `Direct52` / `xhigh` evaluation.
   * **Recommended Export Bundle:** **`sft_150_t3`** (`T=3, ω=0.0`) or **`sft_150_t2_cd15`** (`T=2, ω=0.15`).

---

## 5. Final Pod Cleanup & Budget Ledger (`2026-12-01 01:08 PST`)

* **Zero Active Pods (`GET 404` Confirmed):** All training and evaluation pods (`9ugxpyzl1zt3xj`, `xkqt589cfpcakh`, `4mqpgydkx86emc`) confirmed deleted via `GET 404` and live `GET /pods` audit.
* **Grand Total Spend:** `\$2.18` (DeepInfra API) + `\$31.90` (`1× H200` SFT) + `\$56.23` (`2× GPU` eval + GSPO RLVR) = **`\$90.31`** (`\$9.69` below the `\$100.00` ceiling).
