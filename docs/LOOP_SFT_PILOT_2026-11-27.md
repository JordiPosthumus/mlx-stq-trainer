# Loop SFT pilot on pack revision 2.0 — run card (started 2026-11-27)

Goal: does the loop (core 24-31 re-run T times, gated entry) make DeepSeek-V4.1-Flash-1017 better at **coding**
(LiveCodeBench v6, agentic SWE work) than the matched no-loop control? The pilot is a go/no-go on held-out loss; the
benchmark comparison follows once looped generation exists in sushi. Design: [LOOP_SFT.md](LOOP_SFT.md).

## Ground rules
- **No benchmark content in training.** Every training rows file passes `tools/loop_decontam.py` (word 13-gram
  containment of benchmark statements + reference solutions/patches/tests, benchmark repos, repo links); the trainer
  refuses rows without a passing receipt. Benchmarks covered: LiveCodeBench v5+v6, HumanEval+, MBPP+ now; SWE-bench
  Verified/Pro, DeepSWE, Terminal-Bench 2.x-4.1 via the agentic curator's `bench_texts.jsonl`.
- Pack **revision 2.0** only (the trainer and producer read pair-major experts since 5ab69b6; revision 1.0 entries are
  never mixed in — the binding hashes every shard header).
- Fresh checkout of `main`; record `git log -1 --oneline` with every result.

## Data (under /Volumes/Mover/model-work/loop on the M5)
| Set | Rows | Tokens | Notes |
|---|---|---|---|
| `pilot/rows.clean.jsonl` | 620 (468 direct + 32 think Jackrong, 120 luvette KL-only) | 492k | decontam: 0 dropped |
| `think16k/rows.clean.jsonl` | 130 (88 think ≤16k, 42 direct fallbacks) | 542k | Jackrong minus pilot, E1 and E1 near-dups; decontam: 0 dropped |
| `agent-train/rows.clean.jsonl` | 204 multi-turn (150 short agent, 29 SWE distill 12-24.5k, 25 terminal) | 906k (22% supervised) | full benchmark set incl. SWE-bench/DeepSWE/TB: 0 dropped |

Producer time is per row as much as per token, so the pilot was capped at the rows produced by 17:30 (132 of 620: 103
sup, 29 KL-only) to put the producers on think16k + agentic. `make_train_r2.py` (in the data dir) takes every row
with an entry (`tools/loop_train_subset.py`), holds out a **32-row val mixed like the training data** (16 pilot direct,
8 think16k think-mode ≤ 4k, 6 short agentic, 2 terminal; first in file order under a length cap, never by outcome; the
29 SWE trajectories all stay in training) and re-runs the decontamination on every file it writes. The trainer takes
`--rows val.clean.jsonl` first, so `--val-rows 32` is exactly that file.

## Evals (teacher-forced, `tools/loop_eval.py`)
| Set | Items | Tokens | Read |
|---|---|---|---|
| `evalset-code` | E1 150 held-out Jackrong (training src_ids + 8-gram near-dups excluded), E2 HumanEval+ 164, MBPP+ 200 | 219k | code NLL, paired |
| `evalset-stop` | E3 39 held-out reasoning prefixes cut at 3,072 tokens (full traces ≥ 4k) | 143k | log P(`</think>`) mid-reasoning (early-stop risk) |
| `evalset` | GSM8K-direct 300 | 23k | retention only |
| `evalset-agent` | 23 held-out trajectories | 350k | NLL per segment (reasoning / tool call / content) |
LiveCodeBench v6 vs all Jackrong prompts: 0 hits (13-gram containment ≥ 0.2).

## Entry production (pack 2.0, `cpu_spec_produce_swap.py`, one chip class per host)
| Host | Work |
|---|---|
| Studio (M1 Ultra) | GSM8K eval, then the odd half of the pilot keys (`chain_pilot.sh`), then agentic |
| M5 Max | after the 2.0 pull: sidecars, then the even half of the pilot, `evalset-code`, `evalset-stop` (`chain_m5.sh`) |
| opentestimony-mini (M4 Pro, FastExt) | `think16k` on a 2.0 boundary-20 view (`/Volumes/FastExt/kforge-mlxtrainer/loop`) |
| M2 Max (64 GB, `~/kforge-loop`) | every eval set (`produce_eval_m2.sh`: agent, stop, code, rest of GSM8K), so the Studio is free for benchmarks |
**GPU producer check (2026-11-27, `tools/prefix/b20/mlx_b20_validate.py`, pack 2.0, M5):** `MlxPrefixProducer`
(layers 0-19 on MLX) runs at 4.9 ms/token vs 24-31 ms/token for the CPU spec producer, but it is **not** a drop-in:
on 4 agentic rows the boundary-20 state differs by 2.6 / 4.5 / 7.6 / 9.8 % relative L2 at 0.8k / 3.6k / 6.8k / 10.4k
tokens (`pre` up to 0.95), and through the stock layers 21-39 the row NLL moves by +0.004 and +0.030 nats/token with
per-token |dlogp| p99 0.25 / 1.42, growing along the sequence: a long-context attention discrepancy, not bf16 noise.
CPU production stays the reference; finding the bug (layer-by-layer CPU vs MLX diff) would make round 3 ~5x faster.
Entries from the Studio and the mini are synced to the M5's Mover before training. The agentic M5 half is shared: the
M5 walks its key list forward, the Studio (after its own half) walks it backward, and both lists are capped where they
meet. Measured: ~22 ms/token (mini, long rows), ~25 ms/token (Studio), ~40 s/row fixed + ~25 ms/token (M5).

**GPU producer follow-up (2026-11-27, mini M4 Pro, think16k, pack 2.0): no port bug; the boundary-20 state is chaotic
in bf16 rounding.**
- Op by op (`tools/prefix/b20/mlx_b20_op_diff.py`: each GPU op fed the CPU spec's own input; layers 1, 2, 3, 14 of a
  3.8k row): bf16 outputs ≥ 99.99% bit-equal (rel ≤ 3e-5), HC mixes rel ~1e-6, router scores rel 5e-8 with identical
  top-6, indexer selection and candidates identical, MoE output rel 2.5e-4.
- Layer by layer (`mlx_b20_layer_diff.py`, teacher-forced): every layer 0-19 is within 0.02-0.4% rel L2 of the spec
  on the spec's own input (611 and 3,828 tokens). Running free, the gap compounds to ~10% per token by layer 19.
- Noise floor (`cpu_noise_control.py`): the CPU spec itself with ±1 bf16 ulp on 20% of h after layer 0, no GPU
  anywhere (its unperturbed twin reproduces the stored entry bit for bit), drifts from the stored entries exactly as
  far as the GPU producer does (`mlx_b20_validate.py --control-entries --skip-logprob`):

| Row | Tokens | BOS share of ‖h‖² | Whole-row rel L2, GPU / control | Per-token median rel, GPU / control | `pre` max, GPU / control |
|---|---|---|---|---|---|
| lp000002 | 611 | 0.989 | 1.46 / 1.55% | 8.9 / 8.9% | 0.38 / 0.25 |
| lp000032 | 828 | 0.979 | 1.42 / 1.37% | 8.7 / 8.7% | 0.18 / 0.20 |
| lp000012 | 3,828 | 0.924 | 3.07 / 3.04% | 9.6 / 9.6% | 0.66 / 0.34 |
| lp000087 | 7,005 | 0.872 | 4.56 / 4.55% | 10.6 / 10.4% | 0.21 / 0.34 |

- The whole-row rel L2 rising with length is BOS weighting: token 0's norm is ~250x the median token's and holds 99%
  of ‖h‖² at 0.6k tokens, 75% at 16k. Per-token errors are flat along each row.
- So ≲1% vs the CPU entries is out of reach for any producer that is not byte-identical to this CPU; by the driver's
  note, that includes the CPU spec on another chip. GPU speed on the mini: 21.2 ms/token (4 rows, 12.3k tokens, peak
  7.6 GB), no faster than the mini's CPU (~21-24 ms/token). The ~5x is the M5 Max's.
- Log-prob noise floor through layers 21-39 (M5, 2026-11-27 ~21:10, the 4 rows above, 10,255 targets, vs the CPU
  entries): GPU entries |dlogp| p50 0.0096 / p99 0.389 / max 1.19, mean |dNLL| 0.0026 (signed -0.0021); the 1-ulp CPU
  control p50 0.0092 / p99 0.374 / max 0.98, mean |dNLL| 0.0015 (signed +0.0013). Same per-token distribution as the
  control; row-level shifts of the same order (4 rows). **Accepted for training and eval entries** (`mlx_b20_produce.py`,
  producer `mlx-stq`). Producers are mixed within sets tonight (training: CPU from M5/Studio/mini/M2 + GPU from
  M5/vejasmb/mini/Studio/M2; evalset-agent: CPU + GPU); paired comparisons use the same entries for every arm.

Review 2026-11-28 (adversarial, code + unattended automation), fixed the same night: the mini's GPU list re-made two
rows its stopped CPU run had already moved (duplicate keys would have blocked the full run); the step-100 watcher now
stops the pilot only after the full-run files are built and every entry is sha-verified, launches from a pinned
worktree, and runs detached; lcb_eval retries request errors instead of scoring them, grades one answer at a time,
summarizes only --ids and exits non-zero when problems are unanswered (DeepInfra 60 re-graded: 48/60, two answers had
timed out under parallel grading). Known, not used tonight: swe_mini reuses a stale swebench report when an instance is
re-run, and its arm/checkpoint guard compares the /v1/models id (which does not reflect --loop).

## Training (M5)
Checks on pack 2.0 (main 5827bfd): gate PASS (S1 T=1/2/3 at init == stock bit for bit, S2 teacher == stock, S3/S3b one
step moves exactly the gate of the entry feeding the last pass); 2-step smoke OK; sushi V1 KLD 0.000000000 / top-1 1.0
at T=1 (real export) and T=2/3 (zero export) on the real pack.

Probe (two 20-24k-token agentic rows at T=3, one row per pass): 1215 s for 44k tokens, **peak 88.7 GB** — no
`--low-mem` needed. A pass costs ~90 s fixed (every touched expert of layers 21-39 decoded once per pass) + ~25 ms/token
at T=3, so passes are formed by a token budget, `--pass-tokens 24576` (b407e60; val batched the same way, 5c3eef8):
short rows share a pass, a 24k row goes alone and memory stays ≲ 90 GB.

Loop arm first, control only if the loop earns it (pre-registered):
- `tools/loop_sft_train.py --core 24-31 --max-train-passes 3 --gate-lr-mult 20 --lam-stop 0.2 --stop-ce-mask-below 8192
  --rows-per-step 2 --pass-tokens 24576 --val-rows 32 --val-every 100 --ckpt-every 100` over val + pilot + think16k +
  agentic. Steps from the cost model above (~1.5 epochs); the first 10 steps' times are checked against it (the
  estimate rule) and the run restarted with corrected steps if they disagree.
- **Go/no-go at step 100:** `loop_gain_by_T["2"]` (val NLL with gates zeroed − trained) ≥ 0.01 nats/token. Below that,
  stop: the loop is not being used and the control is not needed.
- Then the matched control (`--control`, same data/steps/seed), and `loop_eval` with arms base, ctl, loop T1/T2/T3 and
  `loop0` (gates zeroed) T2/T3 on every eval set.

**Result at step 100 (2026-11-28 03:54, `runs/loop-sft-pilot-r2`): NO-GO.** Full 32-row val, nats/token:

| | T=1 (stock) | T=2 | T=3 |
|---|---|---|---|
| trained | 0.5173 | 0.4142 | 0.4194 |
| gates at 0 (trained LoRA, no looped state) | | 0.4201 | 0.4201 |
| `loop_gain_by_T` | | **0.0059** | 0.0007 |

The core + coda LoRA (the SFT itself) is worth 0.097 nats; the looped state adds 0.0059 at T=2, below the 0.01 rule, and
nothing at T=3. Probe val (8 rows) gain at T=2: −0.0002 / 0.0034 / 0.0035 at steps 25 / 50 / 75, while the largest gate
grew 0.019 → 0.058 → 0.069 (step 100): the gates open, the loop's contribution stays small. Step times: T=2 50 s + 15.7
ms/token, T=3 62 s + 22.9 ms/token. The pilot keeps training (nothing else needs the GPU until a variant is chosen); its
step-100 checkpoint is benchmarked on LCB v6-20 at T=2 with LoopCD (ω 0.25, ref first), since looped Qwen's evidence was
benchmark accuracy, not teacher-forced NLL.

Variants on rounds 2 + 3 (`$L/train_variant_r3.sh`, same val and rule; `$L/memprobe_variant.sh` first):
- **A:** KL anchor 0.2 → 0.05, entry rank 64 → 128, core 24-31.
- **B:** core 24-35 (coda 36-39), entry rank 128, KL 0.1, `--pass-tokens 24576`. In stem mode pass 0 and the teacher
  coda are forward-only, so at T=2 B runs the same 35 forward / 16 trained layer visits as the pilot (3 + 12 + 4 + 12 + 4
  vs 3 + 8 + 8 + 8 + 8); at T=3 47 / 28 vs 43 / 24: ~+17 % activation memory on T=3 passes (hence the probe on the
  longest rows). sushi reads the core span and entry rank from `loop.json` (its 64-slot layer limit allows B up to T=3).

**Pilot stopped at step 130** (probe gain at step 125: 0.0038, flat). **B launched 2026-11-28 05:34** (user's choice),
`runs/loop-sft-r3-B`, pinned worktree `tree-train-r3b` at 6dcc50b, rounds 2 + 3 (train-r3: all 467 round-3 rows,
sha-verified against their relay manifests and receipts, decontaminated with 0 drops; 872 sup + 29 ret rows).
- **Memory probe** (two ~24.4k-token rows, each its own pass, both at T=3): peak **100.8 GB** (pilot 88.7 GB on the same
  shape), 1281 s for 48.9k tokens. With MLX's ≤ 8 GB buffer cache (not in peak_gb) ≤ 109 GB, under the 115.4 GB
  recommended working set.
- **Adversarial review (2026-11-28) and what changed:**
  1. *The metric credited the loop with adapter capacity.* The entry mixer reads `[state, anchor]`; its anchor half is an
     input adapter that needs no loop, and `zero_loop` removes it too. Fixed: `LP.anchor_only_loop` (gs = 0, a[:D] = 0,
     gm / a[D:] / b kept); every val logs `nll_by_T_anchor` and **`loop_state_gain_by_T`** (anchor-only − trained) at
     T = 2, and `loop_eval` has a `loopanc:<ckpt>@T` arm (3ee6e6e). B doubles the entry rank, so its `loop_gain_by_T`
     is inflated relative to the pilot's: **B's go at step 100 is `loop_state_gain_by_T["2"]` ≥ 0.01** (stricter than
     the pre-registered gates-0 rule, which is still logged for comparison).
  2. *`--pass-tokens 20480` bought no memory:* a row over the budget goes alone, so the worst pass is the longest row at
     any budget; it only added ~31 split passes. Back to 24576.
  3. The launch script gained `RESUME=<ckpt>`; `bench_ckpt2.sh` exports with the pinned tree.
  4. Cost: ~1.08× the pilot per step on the same data (the trained-visit cost dominates the T=3 increase), and train-r3
     steps average 8.2k tokens vs the pilot's 5.4k: ~25 h of steps for 400.
  5. Val time: the step-0 val runs T = 1 only (every depth is the stock model at init; T = 1 must reproduce the pilot's
     0.5172749203128533), and gates-0 runs at T = 2 only (it is the same number at every T ≥ 2 by construction).
  6. Round-3 producers and relays stopped before launch (a late duplicate entry would make every later index refuse).
  7. LCB v6-20 has ~±11 pp standard error: a smoke test for a checkpoint, not evidence of a loop effect.
- **Timeline:** step-100 full val ≈ 13:00 Sat; 400 steps ≈ Sun 11:00-12:00. Checkpoint 100 → LCB v6-20 at T=2 +
  LoopCD on the Studio (`bench_ckpt2.sh`, queued behind the pilot's run).
- **Pilot step-100 checkpoint, per row on its own 32-row val (M2, `loop_eval`, all T = 2; 2026-11-28).** The M2
  reproduces the trainer (loop 0.4140 vs 0.4142, gates-0 0.4203 vs 0.4201). Mean per-row NLL by val source:

  | rows | n | base | gates-0 | anchor-only | loop | LoopCD 0.25 first | looped state (anchor-only − loop) |
  |---|---|---|---|---|---|---|---|
  | direct (Jackrong solutions, no thinking) | 16 | 0.3415 | 0.2339 | 0.2301 | 0.2265 | 0.2243 | +0.0036 (12/16, p 0.002) |
  | think (Jackrong thinking traces) | 8 | 0.7144 | 0.7205 | 0.7279 | 0.7377 | 0.7510 | −0.0098 (0/8, p 0.008) |
  | agent (masked) | 8 | 0.6709 | 0.4928 | 0.4755 | 0.4653 | 0.4644 | +0.0102 (7/8, p 0.022) |
  | all | 32 | 0.5171 | 0.4203 | 0.4159 | 0.4140 | 0.4160 | +0.0019 (19/32, p 0.27) |

  - The pilot's 0.0063 gates-0 gain is 0.0044 entry anchor adapter + **0.0019 looped state** (not significant overall).
  - The think rows are this model's own reasoning (the Jackrong set is a DeepSeek-V4.1-Flash distill), so the stock model
    already fits them best: fine-tuning loses 0.006 there and every loop component loses more (state −0.010, LoopCD
    −0.013). The direct and agent rows gain from the state; agent rows most, mainly in their (non-self) reasoning spans.
  - A val mean over these three sources is dragged by the think third for any change that moves the model, which is
    part of why the pilot's mean gain was small. Post hoc, small n; the per-source table is reported with every
    checkpoint from now on; the pre-registered rules stand.
  - LoopCD (ω 0.25, ref first) does not lower teacher-forced NLL (all: −0.0020); its Studio LCB run measures decode.
  - `loop_eval` paired stats keyed rows by id, and this val reuses ids across sources: 7 of 24 rows dropped from the
    paired stats (means unaffected). Fixed: paired by item position (f7f67aa).
- **B step 25 (probe, the same 8 rows):** loop gain 0.0017 (pilot at step 25: −0.0002), looped state 0.0031 (pilot at
  step 100 on these rows: 0.0003). Peak 95.6 GB. 203 s/step vs the pilot's 144 s, all from row length (7.7k vs 4.0k
  tokens/step; per token T = 2 14.9 vs 15.9 ms, T = 3 24.1 vs 23.9 ms).
- **B's step-100 rule, user decision 2026-11-28 09:40:** B continues to step 200 whatever the step-100 val says; the
  decision is made at step 200 on LCB v6-20 (B-200 at T=2 + LoopCD, `bench_ckpt2.sh … 200`, queued) plus the step-200
  val and its per-source read. Reason: the gate is a mean over three val sources, one of which (the model's own
  reasoning traces) loses under any change to the model, so the mean alone cannot separate drift from damage.
- **M2 queue (`~/kforge-loop/m2_eval_queue.sh`, `queue.txt`):** one arm per invocation (per-arm cache), base computed
  once per set; each B checkpoint (rsynced by `sync_b_ckpts_m2.sh` on the M5, optimizer excluded) gets its pilot-val
  read (loop, anchor-only) before the next arm. The pilot's code and agent sets run base / loop / anchor-only / LoopCD
  (gates-0 dropped there: anchor-only is the control; pilot-val keeps both): code ≈ 20:00 Sat, agent ≈ Sun midday.

## Benchmarks (after looped decode lands in sushi, branch `loop-dsv41`)
- Engine: every arm on **sushi 1.8.1**. Base = the 1.8.1 release (MLX engine: the default on the M1 Ultra, and the
  engine the loop runs on). The looped arms use the loop commits ported onto v1.8.1 (local branch `loop-dsv41-181`,
  never pushed), whose loop-off path is v1.8.1's. The first loop branch sat on a 2026-11-24 main, 192 commits behind.
- Per checkpoint: LiveCodeBench v6, 60 medium+hard problems (from one base pilot over the 132), high effort, 32k cap,
  temperature 1.0, one request at a time. Detects only ~14-18 pp.
- Final checkpoint: SWE-bench Verified-mini (50; django + sphinx build natively on arm64), mini-swe-agent, same
  scaffold for every arm. Detects ~15-19 pp.
- Once on base: DeepSWE 10-task seeded subset (amd64 emulation) vs the published 74-77.
- Not runnable here: FrontierCode-AA 2.0 (private tasks); SWE-bench Pro and Terminal-Bench 4.x are impractical
  (amd64-only images, 1-8 h agent timeouts).
