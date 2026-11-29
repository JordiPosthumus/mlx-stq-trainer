# Looped DeepSeek-V4.1-Flash-1017 — Rounds 1–4 Audit vs. `loopedqwen` & Round-5 (`r5`) Plan (2026-11-29)

Independent code, data, and evaluation review of the looped `DeepSeek-V4.1-Flash-1017` (`STQ 1.75bpw`, boundary-20 stem layout) training effort through Round 3 (`B-200`) and active Round 4 (`B'`, `loop-sft-r4-Bp`), benchmarked directly against the reference `Qwen3.8-27B` implementation in [`jasontitus/loopedqwen`](https://github.com/jasontitus/loopedqwen) (`v2` → `v3` → `v3.1` + `LoopCD-Hidden`), followed by the concrete Round-5 (`r5`) on-policy DeepInfra `1017` data, architecture, and 4-Mac execution plan.

---

## 1. Executive Summary of the Code & Run Audit

### 1.1 What Is Verified Sound in `exl3_mlx/loop.py` and `exl3_mlx/loop_sft.py`
1. **Bit-exact stock identity & gradient integrity:** In `lora_mode="stem"`, prelude layers (`21–23`) and pass `0` carry no adapters and are detached from autograd. `T = 1` is structurally bit-identical to the stock pack, and zero-initialized entry gates (`gs = gm = 0`) plus zero-initialized LoRA `B` matrices make `T = 2` and `T = 3` bit-identical to stock at step `0` (`0.5172749` val NLL across Pilot, `B`, and `B'`).
2. **Faithful loss & optimizer mechanics:**
   - `teacher_states` computes the free `T = 1` stock reference from `s_0` through the frozen coda without re-running the stem.
   - `head_ce_kl` implements chunked cross-entropy, sparse top-128 teacher KL with residual tail-mass accounting (matching `loopedqwen`'s `sparse_kl_div`), and the one-sided stopping penalty (`</think>` in `B`; `</think>` + `<eos>` via `--guard-eos` in `B'`, plus `--kl-stride 64`).
   - `--gate-lr-mult 20` lifts Adam's zero-init step-size ceiling (`sum_t lr_t`) with zero weight decay on gates and separate gradient-norm clipping between entry parameters and LoRA weights.
   - Every cached boundary-20 entry and saved checkpoint is SHA-256 verified before load/resume.
3. **Training-to-serving fidelity (`sushi`):** Deployed `sushi` (`--loop`, `--loop-depth 2`) matches the Python trainer on `B-200` with mean KL `0.0036` at `T = 2` vs. the `0.0037` implementation floor at `T = 1` (`98.5%` / `97.2%` top-1 agreement).
4. **Genuine teacher-forced improvements (`B-200`):** Held-out val NLL at `T = 2` improved `0.5173 → 0.4337` (step 100) `→ 0.4003` (step 200, `loop_gain = 0.0165`, anchor-isolated `state_gain = 0.0070`). Held-out `evalset-code` NLL improved on `163/164` HumanEval+ (`0.229 → 0.190`), `150/150` held-out Jackrong (`0.338 → 0.247`), and `196/200` MBPP+ (`0.812 → 0.662`), while `evalset-stop` (`~3.4k–4.2k` prefixes) lowered `log P(</think>)` by `-5.59` nats vs. stock.

### 1.2 Why `B-200` Did Not Gain on LiveCodeBench `R13` (`3/13` vs. Stock `4/13`) — and What Still Affects `B'`
Comparing `loop.py` / `loop_sft.py` / `loop_data_build.py` line-by-line against `loopedqwen` (`looped_qwen38.py`, `train_loop.py`, `docs/V3_PLAN.md`, `docs/V3_OUTCOME_AND_RECOVERY_PLAN.md`, `docs/V31_AND_LOOPCD_REVIEW.md`) identifies **six concrete gaps**—two of which still constrain `B'` (`loop-sft-r4-Bp`) during Round 4:

| # | Gap vs. `loopedqwen` | Mechanism in Current DeepSeek Setup | Impact & Fix |
|---|---|---|---|
| **1** | **Epoch starvation & zero upsampling of long rows (`LoopSFT.plan`)** | `k = step * rows_per_step + j` advances monotonically even on `ret` draws (`25%`). Across `200` steps (`400` slots), `B'` visits only **~300 of 972 `sup` rows (`31%` of 1 epoch)**—seeing **~15 of the 100 new `r4/long` rows by step 100** and **~31 by step 200** (~69 GB of produced `r4` entries never touched). | **Critical (`r5`):** Separate `sup`/`ret` cursors, upsample curated long/hard `1017` rows (`35–45%` share), and run `500–600` SFT steps. |
| **2** | **Effort-tag conditioning cliff (`dsv41_chat.py` vs. `lcb_eval.py`)** | All Jackrong traces were generated at `max` (`100`) and retroactively bucketed (`<2k → 50`, `2k–8k → 75`, `≥8k → 100`). Every `≥8k` trace in training has `Reasoning Effort: 100`, while `75` (`high`) *exclusively* precedes `<8k` traces—yet M5 `gate100` and `lcb_eval` default to `--effort high` (`75`). | **Critical:** Evaluate `B'` at `EFFORT=max` (`100`) now; in `r5`, generate true `effort="high"` (`75`) and `effort="low"` (`50`) `1017` traces on DeepInfra and pass explicit `effort` to `Encoder.row()`. |
| **3** | **Omitted `(pass_idx, rem_idx)` conditioning & `CrossPassMixer`s** | `looped_qwen38.py` has 16 per-layer `CrossPassMixer`s (`rank=128`), learnable `RMSNorm` channel weights in `WorkspaceEntry`, and `(p_idx, rem_idx = T - 1 - p)` conditioning on Entry, Mixers, and every `LoRALinear`. `loop.py` has one boundary `Entry_p`, no `CrossPassMixer`s, and unconditioned `core_lora`—so Pass 1 computes the **exact same tensor `s_1`** whether `T = 2` (feeding Coda) or `T = 3` (feeding Pass 2) runs. | **High:** Explains why `B-200` was flat from `T = 2` to `T = 3` (`0.40035` vs. `0.40023` val NLL) while `loopedqwen` gained `+5.8 pp` (`T=2→3`) on LCB v6. Port `rem_idx` conditioning + mixers into `loop.py` (layers `24–39` only; **100% of boundary-20 entries stay valid**). |
| **4** | **Unverified SFT code, stripped Direct fallbacks, off-policy `0731` rows, & no Stage 2 RLVR** | `r4` built with `verified_ids: null`; Rounds 1–3 stripped `<think>` off 42 `>16k` items into Direct mode; `~27%` of supervised tokens come from `deepseek-v4-flash-0731` (`scale-swe`); no execution-verified RLVR stage. | **High:** In `loopedqwen`, pure SFT also had `+10/-9` coding churn (`v2`); unit-test rejection sampling + Stage 2 GSPO RLVR (`+0.30` `T>1` bonus) unlocked `54.8%` recovery of `T=1` failures. |
| **5** | **`LoopCD-Hidden` at `T = 2` vs. `T = 3`** | Commit `ffd7d06` disabled `LoopCD` at `T = 2, ref="first"` because `s_1 - s_0` extrapolates the static `core_lora` jump (`s_0` has no LoRA). At `T = 3, ref="prev"` (`s_2 - s_1`), both passes share `core_lora`, isolating pure recurrent refinement. | **Medium-High:** Matches `loopedqwen` `v3.1`, where `T = 3, ω = 0.15, ref="prev"` was the `+3.2 pp` (`+10.0 pp` LCB) default once `T = 3` is properly conditioned and trained (`>24k` rows currently capped at `T ≤ 2`). |
| **6** | **1.75-bpw STQ cap ceiling & `R13` sample size** | Full-precision `1017` on DeepInfra passes `4/4` on `smoke4` and `70.6%` on `hard80`, whereas local `1.75-bpw` STQ stock passes `1/4` on `smoke4` and `4/13` on `R13` (`9/13` hitting the 32k cap). `n = 13` at `temp = 1.0` (1 seed) only detects `≥6`-pair swings. | **High:** Evaluate on a stratified `n = 40..60` medium+hard LCB v6 subset; port loop to `sushi` **Cooler** on M5 (`~2.4×` faster decode) once signal is confirmed. |

---

## 2. Storage & Cluster Resource Rules (`r5`)

### 2.1 External-Drive Storage Invariant (`/Volumes/Mover`)
- **All new data, DeepInfra raw/verified traces, `rows.jsonl`/`rows.npz`, sidecars, boundary-20 entries, and new `--out` run directories MUST live on `/Volumes/Mover/model-work/loop/`** (`1.2 TiB` free on `/Volumes/Mover`, vs. `45 GiB` free on the M5 internal `/System/Volumes/Data`).
- Do **not** write new datasets, sidecars, or checkpoints under `~/kforge-mlxtrainer/` or `~/experiments/` on the M5 internal SSD. Once `B'` pauses at the step-100 gate, finished directories on `~/` (`loopsrc/`, completed `runs/`) can optionally be relocated to `/Volumes/Mover` behind symlinks.
- Ask before exceeding `~150 GB` of net new disk usage for a round; never delete or overwrite existing entries, packs, or run logs.

### 2.2 Live 4-Mac Hardware & Division of Labor (Verified 2026-11-29 12:33)

| Machine | Specs & Free Disk | Current Active Workload | Role in `r5` Prep (Zero Contention With Active Jobs) |
|---|---|---|---|
| **M5 Max** | `128 GB` RAM · `/Volumes/Mover`: **`1.2 TiB` free** (`/` internal: `45 GiB`) | `B'` (`loop-sft-r4-Bp`, step 50 `probe_val` in progress) + `gate100.frozen.sh` waiting | Holds `/Volumes/Mover/model-work/loop/r5/` canonical store; joins GPU entry production (`mlx_b20_produce.py`) whenever `B'` pauses/completes. |
| **Studio (`M1 Ultra`)** | `/`: **`228 GiB` free** · holds `~/.config/deepinfra.key` | `bench_queue.v3` on GPU (`06-stock-smoke4-max` → `08-stock-R13-max` + `07-r4Bp-100-smoke4-max`) | **CPU + Network (0 GPU):** Streams DeepInfra `deepseek-ai/DeepSeek-V4.1-Flash-1017` completions (`concurrency=16..32`) and runs sandboxed Python subprocess unit-test / speedup verification, syncing verified JSONL back to Mover. *(Never print or copy `~/.config/deepinfra.key`.)* |
| **M2 Max** | `64 GB` RAM · `/`: **`208 GiB` free** · `~/kforge-loop/view` (pack 2.0 L0–19) verified | **Idle (`no_server`, load `1.78`)** | **Available immediately (CPU + GPU):** Runs `sidecars_for_rows.py` and `mlx_b20_produce.py` GPU boundary-20 entry production on verified `r5` slices right away while M5 and Studio GPUs stay on `B'` and `benchq`, relaying SHA-verified entries to `/Volumes/Mover/model-work/loop/r5/entries-m2gpu`. |
| **Mac mini (`M4 Pro`)** | `/`: `27 GiB` · `/Volumes/FastExt`: `23 GiB` (`pack 2.0` view staged) | `mlx-serve` (`PID 31397`, `pack_bonsai_T3_mtp` on `:11239`) — **do not stop without user approval** | **Niced CPU now (`sidecars` / test verification)**; if user approves stopping `31397`, joins GPU entry production in small slices via the SHA-verified stream-and-delete relay (`mini_move_verified.sh`). |

---

## 3. Round-5 (`r5`) On-Policy `DeepSeek-V4.1-Flash-1017` Dataset Plan

### 3.1 Sizing Around the Real Bottleneck
- **DeepInfra API generation (`https://api.deepinfra.com/v1/openai`, `deepseek-ai/DeepSeek-V4.1-Flash-1017`):** Single-stream speed is `~140–150 tok/s`; at `concurrency=24`, generating `3M–4M` tokens takes **~15–20 minutes** and only a few dollars (public prompts only; zero PII).
- **Boundary-20 entry caching (`40,960 B/token` = `~41 GB / 1M tokens`):** `2.5M–3.0M` net new supervised+prompt tokens = **`~105–125 GB` on `/Volumes/Mover`** (within the `150 GB` budget) and **~1.5–2 hours** of GPU producer time pipelined across **M2 Max** (starting immediately) + **M5 / Studio** (as slots open).

### 3.2 Four-Bucket `1017`-Native Verified Mix (`/Volumes/Mover/model-work/loop/r5/`)

Adapted from `loopedqwen/scripts/build_v3_dataset.py` with strict 8-gram Jaccard (`< 0.5`) and dual-tokenized 13-gram (`loop_decontam.py`) exclusion against **LiveCodeBench v5/v6, HumanEval+, MBPP+, SWE-bench Verified/Lite/Pro, DeepSWE, Terminal-Bench 2.0–4.1, AIME 2022–2025, GPQA Diamond, and all held-out `evalset*` splits**:

1. **Bucket 1 — True `effort="high"` (`75`) Verified Competitive Coding, Multi-Function Bug Repair & `TLE → AC` Optimization (`~140` verified rows, `~1.5M` tokens):**
   - Sample `deepseek-ai/DeepSeek-V4.1-Flash-1017` on DeepInfra explicitly with `reasoning_effort="high"`, `max_tokens=32768`, `temperature=0.8` (`k = 1..2` tries).
   - **Mandatory verification gate:** Keep *only* completions whose extracted code passes 100% of sandboxed unit tests (and achieves `≥2.0×` measured speedup over the naive baseline on `TLE → AC` optimization items).
   - **Explicit effort preservation:** Encode with `Encoder.row(..., effort=75)` so `Reasoning Effort: 75` carries its true `1017` length distribution (`2k–28k` tokens) with zero artificial `<8k` ceiling.
2. **Bucket 2 — True `effort="low"` (`50`) + `Direct` (`thinking=False`) Execution Tracing & Clean Code (`~140` verified rows, `~0.4M` tokens):**
   - `50%` Direct (`</think>` opener, preserving `1017`'s natural docstring/inline-comment style) and `50%` `effort="low"` (`50`) across stateful execution simulation (`bitmask_fsm`, `monotonic_stack`, `dp_grid`, `sliding_window`) and unit-tested Python tasks.
   - Replaces the 42 stripped Direct-fallback rows from Rounds 1–3 (`think16k` items where `<think>` was discarded because reasoning exceeded `16k`).
3. **Bucket 3 — Clean `1017` Multi-Turn Tool / Agent Trajectories (`~60–80` rows, `~0.6M` tokens):**
   - Retain already-cached `v4.1flash` agent rows (`denovoswe`, `pupno`, `nemotron`), **drop 100% of off-policy `deepseek-v4-flash-0731` (`scale-swe`) rows**, and top up multi-turn DSML tool-call trajectories via `1017` on decontaminated `agentic` train prompts.
4. **Bucket 4 — CPU-Verified Reuse of Existing `max` (`100`) Cached Jackrong Entries (`$0`, `0 GB` new entries):**
   - Run CPU unit-test / AST / completeness verification over the already-cached `r4/long` (`16k–30.7k` tokens) and `r2/r3` `think` entries so all reused `Reasoning Effort: 100` rows are verified without re-running the boundary-20 producer.

---

## 4. Trainer & Architecture Upgrades for Round 5 (`tree-r5`, Post-Gate)

All changes below operate strictly on layers `24–39` and the data scheduler—**100% of boundary-20 entries (`r2`, `r3`, `r4`, `r5`) remain bit-compatible**:

1. **Scheduler fix (`exl3_mlx/loop_sft.py`):**
   - Maintain independent permutation cursors `k_sup` and `k_ret` so retention steps never skip supervised rows.
   - Add explicit bucket weights (`--long-frac` / per-file repeat or stratified sampling) and run `500–600` steps so curated long and `high`-effort rows receive full multi-epoch coverage.
   - Support `--low-mem` (`keep_ffn_side=False`, recomputing FFN activations) on `>24k` passes so a subset of long rows can also train at **`T = 3`** within `128 GB` on the M5 Max.
2. **Horizon-conditioned recurrence (`exl3_mlx/loop.py` + `sushi` / `vllm_looped_dsv41` export):**
   - Port `looped_qwen38.py`'s `(p_idx = p - 1, rem_idx = T - 1 - p)` conditioning onto `WorkspaceEntry` (`gs`, `gm` + learnable `RMSNorm` weights `norm_s`, `norm_a`) and `core_lora` rank scales (`1 + pass_delta[p_idx] + rem_delta[rem_idx]`), plus optional per-layer `CrossPassMixer`s across core layers `24–35`—giving Pass 1 explicit knowledge of whether it is committing directly to Coda (`rem_idx = 0`, `T = 2`) or writing to an intermediate workspace (`rem_idx ≥ 1`, `T ≥ 3`).
3. **Evaluation & Inference Protocol:**
   - Gate `B'` step 100 using both the pre-registered M5 run and the matched **`EFFORT=max`** Studio run (`07-r4Bp-100-smoke4-max`).
   - Once `T = 3` is horizon-conditioned, evaluate **`T = 3 + LoopCD-Hidden` (`ω = 0.15, ref = "prev"`)** alongside `T = 2 (ω = 0)` on a stratified `n = 40..60` medium+hard LiveCodeBench v6 subset.
   - If local gains hold, port the loop onto `sushi`'s **Cooler** engine (`dsv41-lora-cooler`) on M5 (`~7.5 → ~18 tok/s`) before any paid community-cloud `vllm_looped_dsv41` run, and follow with **Stage 2 GSPO RLVR** if SFT shows symmetric `+W/-L` coding churn.

---

## 5. Immediate Execution Checklist

1. **Let `B'` complete its step-50 `probe_val` and continue undisturbed toward the step-100 gate** on M5 (`logs/train_r4_Bp.pid`, `r4/gate100.pid`).
2. **Stage `/Volumes/Mover/model-work/loop/r5/`:**
   - Write the decontaminated prompt + test-suite builder (`r5/build_r5_prompts.py`) and Studio DeepInfra `1017` streaming generator + sandboxed unit-test verifier (`r5/generate_verify_deepinfra.py`).
   - Run a **5-prompt smoke test** from the Studio across `effort="high"`, `effort="low"`, and `Direct` modes, verifying exact token rendering (`dsv41_chat.py`), unit-test pass/fail gating, decontamination receipts, and throughput/cost projection.
3. **Pipeline entry production onto M2 Max (`~/kforge-loop/view`):**
   - As verified `r5` batches land on `/Volumes/Mover/model-work/loop/r5/`, build sidecars and start GPU entry production on the idle **M2 Max** immediately (`entries-m2gpu`), keeping M5 (`B'`) and Studio (`benchq`) 100% unblocked.
