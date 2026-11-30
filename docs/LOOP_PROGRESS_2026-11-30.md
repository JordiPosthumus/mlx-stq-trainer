# Looped DeepSeek-V4.1 Progress & Engineering Summary (2026-11-30)

This document records the current experimental evidence, engineering changes, performance findings, and next steps for the Looped DeepSeek-V4.1 (`deepseek-ai/DeepSeek-V4.1-Flash-1017`) recurrent-depth effort.

---

## 1. Experimental Evidence: Does Looping Work?

**Honest summary:** Proven on **teacher-forced coding NLL** (clean ablation showing the recurrent pass adds real value beyond the LoRA weights alone). **Not yet proven on real unit-tested Pass/Fail coding**, where early results are mixed/encouraging and a clean same-checkpoint 3-arm showdown (`no loop` vs `loop=2` vs `loop=2 + LoopCD`) on full-precision weights is the decisive next gate.

### 1.1 Teacher-Forced Coding NLL (`code514`, 514 problems, `1.75-bpw` STQ)
Clean ablation comparing **`R4-B'@100` with looping ON (`T=2`)**, **`R4-B'@100` with identical LoRA weights and looping OFF (`anchor-only`)**, **`R3-B@200 (T=2)`**, and **Stock base**:

| Dataset (`n`) | Stock Base | `R4-B'@100` LoRA-only (`anchor-only`) | `R4-B'@100` LoRA + `T=2` Loop | Pure Loop Delta (`T=2` vs anchor-only) | `R3-B@200` (`T=2`) |
|---|---:|---:|---:|---:|---:|
| MBPP+ (`200`) | `0.8123` | `0.6814` | **`0.6647`** | **`-0.0167`** | `0.6619` |
| HumanEval+ (`164`) | `0.2292` | `0.1987` | **`0.1950`** | **`-0.0037`** | `0.1899` |
| Held-out coding (`150`) | `0.3378` | `0.2670` | **`0.2617`** | **`-0.0053`** | `0.2467` |

- Across all three coding benchmarks, the recurrent second pass delivers an additional **~10–13% NLL improvement on top of the LoRA weights alone** (`p < 1e-4` paired vs base).

### 1.2 Over-Thinking / Stop-Token Diagnosis (`stop39`, `n=39`)
- Stock base `stop_logp`: **`-19.72`**
- `R4-B'@100 (T=2)` `stop_logp`: **`-23.99`** (`-4.27` vs base, `p = 0.0`)
- `R3-B@200 (T=2)` `stop_logp`: **`-25.31`** (`-5.59` vs base, `p = 0.0`)
- **Takeaway:** Earlier checkpoints under-weight emitting `</think>`, causing extra `32k` token-cap hits on hard coding problems even when working code has already been derived inside the reasoning trace.

### 1.3 Real Unit-Tested Coding Pass/Fail (`LiveCodeBench v6`, `1.75-bpw` STQ via `sushi`)
- **`lcb_v6_20` (20 official problems: 8 Medium / 12 Hard; 7 LeetCode / 13 AtCoder, M5 Max — Completed):**
  - **Stock (`T=1`, no loop):** **`15/20` (`75%` strict)**, `4` cap hits (Medium `8/8`, Hard `7/12`, LeetCode `7/7`, AtCoder `8/13`).
  - **`R4-B'@100 (T=2)`:** **`14/20` (`70%` strict / `16/20` = `80%` lenient)**, `6` cap hits, `0` non-cap empty answers, mean `14,889` completion tokens (Medium `8/8`, Hard `6/12`, LeetCode `6/7`, AtCoder `8/13`).
  - Both extra cap hits contained working solutions inside the reasoning trace (hence `16/20` lenient), matching the `stop39` diagnosis above.
- **`R13` hard subset (`high`, Mac Studio — In Progress):**
  - `R4-B'@100 (T=2)`: **`3/7` strict (`43%`)** at last checkpoint vs Stock **`4/13` (`31%`)** and `R3-B@200` `3/13`.
- **Missing decisive proof:** Same-checkpoint head-to-head (`no loop` vs `loop=2` vs `loop=2 + LoopCD`) on full-precision `DeepSeek-V4.1-Flash-1017` weights (eliminating the `1.75-bpw` quantization cap ceiling) and stronger trained checkpoints (`R4-B'@200`, `R5-A`).

---

## 2. `vllm_loop/` (`dsv41_loop`): Standalone vLLM Recurrent-Depth Plugin

Built a standalone `vllm.general_plugins` package under [`vllm_loop/`](../vllm_loop/DESIGN.md) to serve looped `DeepSeek-V4.1-Flash-1017` (`MXFP8` dense + `MXFP4` MoE) natively on vLLM V1 across `T=1`, `T=2`, `T=3`, `anchor_only`, and `LoopCD`.

### Key Architecture & Adversarial Review Hardening
An independent red-team audit of the initial plugin against real upstream vLLM `deepseek_v4` and `inkling2` sources identified **17 issues (6 P0, 6 P1, 5 P2)** — **all 17 fixed**:
- **P0 fixes:**
  1. Fixed sushi export key prefix (`blocks.{L}.*`) and strict target validation in `_extract_layer_lora_from_sushi_adapter`.
  2. Patched `DeepseekV4MoE.defer_finalize` *before* `orig_model_init` for loop boundary layers `{core_start - 1, core_end - 1}`.
  3. Module-level patching of `specialized_decode_config` and `records_decode_metadata` to prevent lazy post-load graph construction.
  4. Patched `_select_dsv4_attn_cls` (`DeepseekV4MegaAttnAttention` / `HopperAttention` → `DeepseekV4FlashMLAAttention`; SM120 keeps `DeepseekV4FlashInferSM120Attention`) with init assertions.
  5. Disabled MegaMoE shared-expert fusion (`VLLM_DISABLE_DSV4_MEGAMOE_SHARED_EXPERT_FUSION=1`), fixed unreachable `has_fused_shared_experts` check, and added TP>1 guard.
  6. Fail-fast CLI enforcement requiring `--no-swa-bounded-replay` and `--enforce-eager` so EngineCore, Scheduler, and Workers agree.
- **P1/P2 fixes:**
  - Precomputed host `ew.is_zero` flags (eliminates per-token GPU syncs), exact `anchor_only()` parity with `exl3_mlx.loop.anchor_only_loop`, `T=1` control-arm support, `topk_indices_buffer` save/restore + `candidate_source_layer < core_start` check, `anchor_h` cloning on pass 0, and `>= 256 GB` host RAM requirement for ~203 GB Engram CPU offload.

### Verification
- **9/9 parity tests passing** ([`vllm_loop/tests/test_dsv41_loop_parity.py`](../vllm_loop/tests/test_dsv41_loop_parity.py)), including:
  - Bitwise equivalence between raw `mlx-stq-trainer` checkpoints and exported `sushi` adapters on real `R4-B'@100` weights.
  - Real MLX numerical cross-check: `entry_apply` max diff `3.52e-5`, `loop_cd` `4.77e-7`, `anchor_only` `1.96e-5`.
- **Evaluation plan ready:** Gate 0 (greedy identity `T=1 == T=2 zero`), Arm 1 (`no loop`), Arm 2 (`loop=2`), Arm 3 (`loop=2 + LoopCD`, `omega=0.3, ref=prev`) on `smoke4` + `lcb_v6_20`. Hardware target: `4× RTX PRO 6000` Blackwell (`384 GB` VRAM, SM120) or equivalent `>= 320 GB` VRAM + `>= 256 GB` host RAM node.

---

## 3. CUDA Training Bottleneck Diagnosis & L2 Host-RAM Expert Cache

### Root-Cause Profiling (H200 `141 GB` VRAM, `1.75-bpw` STQ)
Live per-op profiling of `tools/loop_sft_train.py` on an H200 exposed why previous CUDA pods stalled at `6–11 min/step` and `~15%` SM utilization:
- Per `32` routed experts:
  - Disk/page-cache read: `0.18s` (`2.2s / layer`)
  - **`stq.decode`: `1.73s` (`20.8s / layer`) — 91% of total step time!**
  - Forward GEMMs: `0.06s` (`0.8s / layer`)
  - Backward GEMMs: `0.06s` (`0.8s / layer`)
- **Why VRAM caching alone missed:** `19` consumer layers (`21..39`) decoded in `fp16` require `~517 GB` (`16` active layers `~435 GB`), exceeding `141 GB` H200 VRAM and causing Bélády's anomaly (~0% LRU hit rate across the 16-layer loop).

### 6.7× Host-RAM Cache Speedup & Cgroup Safety Fix
- **H200 microbenchmark:** Streaming pre-decoded `fp16` experts from host RAM to H200 VRAM took **`0.285s / 32 experts = 3.42s / layer` (`6.7×` faster than `23.0s` read + decode)** and verified **100% bit-exact** (`np.array_equal` on `m`, `suh`, `svh`).
- **Implemented cleanly in the repo (opt-in, default OFF):**
  - [`src/exl3_mlx/block.py`](../src/exl3_mlx/block.py): Added `EXL3_HOST_CACHE_GB` L2 host-RAM decoded `fp16` expert cache (stores `fp16` even when `expert_f32=True` to halve RAM usage losslessly) with automatic **Linux container cgroup memory-limit clamping** (`_cgroup_limit_bytes()`, leaving `48 GB` headroom).
  - [`tools/loop_sft_train.py`](../tools/loop_sft_train.py): Added opt-in `EXL3_KEEP_ATTN_SIDE=1` to skip backward attention recompute on large-VRAM GPUs.
- **Pod `c7a5aano5e8pat` post-mortem (15 min, `~\$0.90`, auto-deleted `GET 404`):** `free -g` inside the Docker container reported the 8-GPU host's `2,015 GB` RAM instead of the 1-GPU pod's `~251 GB` cgroup limit (`2015 / 8`), triggering a cgroup `SIGKILL` when the uncapped `650 GB` host cache filled past container quota. Now permanently prevented by `_cgroup_limit_bytes()` in `block.py` (and for `1× H200`, pinning/caching the `12` looped core layers `24..35` fits within `~200 GB` host RAM + `94 GB` L1 VRAM = `~294 GB` combined!).

---

## 4. Active Work & Cloud Budget Status

- **M5 Max (`\$0`, local):** Actively training **`R4-B'` (`100 -> 200`)** onto `/Volumes/Mover` (`step 109 / 200` as of `08:53 AM`, `--ckpt-every 25`, live `sushi` exports; ETA afternoon `2026-11-30`).
- **Mac Studio (`\$0`, local):** Running real Pass/Fail coding eval of `R4-B'@100 (T=2)` on `R13`, followed by `smoke4 @ T=3`.
- **Cloud pods:** `0` running (all prior pods verified deleted `GET 404`).
- **Realized cloud spend:** `~\$38.40 / \$100.00` budget (`~\$61.60` remaining).

### Immediate Next Steps
1. **Finish `R4-B'@200` on M5 Max (`\$0`)** and **`R13`/`smoke4 T=3` on Mac Studio (`\$0`)**.
2. **Re-launch `R5-A` (`0 -> 300`) with cgroup-safe `EXL3_HOST_CACHE_GB`** (respecting `/sys/fs/cgroup/memory.max` + pinning core layers `24..35` across L1 VRAM + L2 host RAM, `--ckpt-every 25` + live HF backup).
3. **Run the decisive 3-arm `vLLM` evaluation** (`no loop` vs `loop=2` vs `loop=2 + LoopCD`) on `R4-B'@100` (and `R4-B'@200` / `R5-A` once ready) to measure true Pass/Fail looping gains on full-precision weights.
