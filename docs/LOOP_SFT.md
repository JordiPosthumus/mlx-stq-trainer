# Looped DeepSeek SFT: the looped-Qwen recipe on DeepSeek-V4.1-Flash-1017 (STQ 1.75bpw)

This is a port of the looped Qwen3.8-27B work (`jasontitus/loopedqwen`, v1 → v2 → v3 → v4 gate 0) onto the
boundary-20 STQ trainer. It complements [LOOP_B20.md](LOOP_B20.md), which adds a loop to the pre-registered B20 run.
This file is the Qwen-layout SFT run.

**Status:** CPU-tested on the real `block.Layer` with synthetic weights (43 tests). It has not yet run on the pack.
Section 4 is the first thing to run.

## 1. What carried over from looped Qwen

| Looped-Qwen lesson (where) | Here |
|---|---|
| Adapters inert at T = 1, so T = 1 is the stock model bit for bit. This enables T routing and an exact base comparison (v1-v3) | `lora_mode="stem"`. Prelude and pass 0 carry no adapter. The coda LoRA is used only when T > 1. Tests and gate S1 check that T = 1, 2 and 3 at init are stock bit for bit |
| Detached frozen stem, with the T = 1 teacher free from s_0 (v2 memory fix) | The stem is detached: the backward stops at the entries. `teacher_states` runs s_0 through the frozen coda, which is stock bit for bit (test and gate S2) |
| Gated workspace entry, RMS-matched, zero-init gates (v2) | Same entry, per hyper-connection stream: `x = a + tanh(gs)(rms_match(s) - a) + gm·B(A[s, a])` |
| Train several depths, T ∈ {2, 3, 4}, with P(T=2) ≈ 0.65 (v3 Stage 1B). T = 3/4 gave the hard-task gains | `sample_depth`, `--max-train-passes 3` (4 if time allows), `--t2-prob 0.65` |
| Pass-slot clamp for depth extrapolation (v4 gate 0: T = 5 stable) | Pass p ≥ trained T reuses the last trained entry |
| KL anchor on **all** supervised rows (`--kl-on-all`, λ 0.2), plus retention rows (ret-frac 0.25) (v3) | Defaults: `--lam-kl 0.2`, KL on all rows, `--ret-frac 0.25`, top-128 over the last 256 targets |
| Short traces compressed `<think>` and caused early `</think>` (v3: GPQA -4.6 pp, HumanEvalFix -6.1 pp) | Effort tag set by reasoning **token** count (`dsv41_chat`). `--stop-ce-mask-below` drops CE on `</think>` for short traces. `--lam-stop` adds the one-sided `</think>` guard |
| Drop over-long rows; don't truncate mid-answer (v3) | `loop_data_build.py` drops them, and falls back to the direct answer when the reasoning doesn't fit |
| Verify data; don't trust in-distribution evals (v2's 100/100 came from the training generator) | `--verified-ids`, `--exclude <eval items>`, public-task reads, and **`--control`**: the same LoRA and data trained at T = 1 with no loop. Looped Qwen never ran this control, so this is the first run that separates "loop" from "adapter fit" |
| Gate/mixer lr 1e-4, LoRA lr 3e-5, AdamW wd 0.01 except gates, 5% warmup then cosine to 0.1 (v2) | Defaults. Clipping is per group (LoRA vs loop) |
| Estimate from 10 real steps, p90 × 1.15 (v3 estimation postmortem: 2.3× overrun) | `--time-steps 10` writes `timing.json` with the projection |
| Exact resume (v3 auto-resume) | Checkpoints hold the loop params, Adam state and step. Data order and depth draws come from (seed, step). The resume test checks bit-exactness |

**Not ported yet, and why:**
- **LoopMTP / DFlash2 tap alignment.** DeepSeek's drafter is DSpark: three stages reading layers 37-39. It only matters for serving speed, and sushi has no loop yet.
- **v2's per-layer CrossPassMixer and (pass, remaining) conditioning, and v4's smooth τ basis.** The entry alone gives the recurrence. Add these if the gates stay small.
- **Deep supervision.** It was off in v2/v3 as well.
- **v3 RLVR.** It needs a looped DeepSeek *generator*, which doesn't exist.
- **Per-step thinking mix.** Entries are cached per row, so think vs. direct is chosen once at build time with `--think-frac`.

## 2. Layout, size and cost

- **Core 24-31** (`--core 24-31`) is the closest feasible match to Qwen's proportions: core at 37-62% of depth, a long coda. The loop must stay inside consumer layers 21-39, which all read the single KV from layers ≤ 20.
  - The core starts on index source 24 and spans two index groups.
  - The prelude (21-23) and pass 0 are frozen.
  - The coda (32-39) carries the coda LoRA.
- **Trainable parameters:** rank-16 LoRA on the 8 attention and shared-expert sites in 16 layers is about 31M. Two entries add about 2M, for roughly **33M** (looped Qwen v2: 62.9M).
- **Per row:**
  - 11 frozen layer forwards (prelude and pass 0), plus 8 more for the coda teacher.
  - (T - 1) × 8 core layers and 8 coda layers forward and backward.
  - That is about 22 B20-layer-equivalents at T = 2 and 30 at T = 3, or about 1.3× a B20 row per token.
  - On the M5 Max at B20's measured rate, expect roughly **25-45 s per ~1k-token row**. 1,200 rows (Qwen's 600 steps × 2) would take about 8-15 h. This is unmeasured: step 4 measures it.
- **Entries:** about 45 KB per token. 1,500 rows at about 700 tokens is about 47 GB.

## 3. Data

Build the eval set first (LOOP_B20.md section 6) so training can exclude its prompts. Then:

```sh
# public on-policy traces from DeepSeek-V4.1-Flash-1017 (see the trace survey in the session notes)
#   Jackrong/DeepSeek-V4.1-Flash-Nemotron-Competitive-Coding-Distill  (6,095; final solutions median 263 tok)
#   luvette/DeepSeek-V4.1-Flash-SFT                                    (880 verified short pairs)
python tools/loop_data_build.py --tokenizer ~/.sushi/models/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw \
  --out loopdata --source jackrong:jackrong-0.parquet:2000 --source jackrong:jackrong-1.parquet:1000 \
  --source luvette:luvette.parquet --source ret:retention.jsonl:400 \
  --max-tokens 2048 --think-frac 0.3 --exclude evalset/items.jsonl [--verified-ids jackrong-passed.txt]
```

- **`manifest.json`** reports row counts, think vs direct split, token stats and the estimated entry GB.
- **`--verified-ids`:** run the Jackrong solutions against the upstream `nvidia/Nemotron-RL-coding-competitive_coding` tests and keep the passing ids. This is v3's rule: verify every coding item.
- **Retention rows** (`ret`, KL only) can be any general chat in `{prompt, answer}` form, for example luvette's conversation and knowledge rows, or your own sushi generations.
- **Caching:** cache `loopdata/rows.npz` exactly as the eval set is cached: `sidecars_for_rows.py`, then `produce_loop.sh` with `cpu_spec_produce_swap.py` (LOOP_B20.md section 6, step 2). The Studio and M5 Max can split `keys.txt`.

## 4. First: the gate and a timing run

```sh
H=/Users/jasontitus/kforge-mlxtrainer; VIEW=~/experiments/mlx-stq-trainer-cache/prefix-work/view
MLX_METAL_GPU_ARCH=applegpu_g16s tools/with_gpu_lock.sh loop-sft-gate -- $H/.venv/bin/python tools/loop_sft_gate.py \
  --pack $VIEW --entries loopdata/entries --rows loopdata/rows.jsonl --core 24-31 --out runs/loop-sft-gate
MLX_METAL_GPU_ARCH=applegpu_g16s tools/with_gpu_lock.sh loop-sft-time -- $H/.venv/bin/python tools/loop_sft_train.py \
  --pack $VIEW --entries loopdata/entries --rows loopdata/rows.jsonl --core 24-31 --steps 600 --time-steps 10 \
  --out runs/loop-sft-time
```

- The gate must PASS:
  - S1: stem T = 1, 2 and 3 at init are stock bit for bit.
  - S2: the teacher is stock.
  - S3: one real step is finite, with a non-zero gate gradient.
- `runs/loop-sft-time/timing.json` gives the p50/p90 step time, the projected hours and peak GB. If memory is tight, use `--low-mem` and/or `--rows-per-pass 1`.

## 5. Train the loop arm and its control (one Mac each)

```sh
# M5 Max: the loop
tools/with_gpu_lock.sh loop-sft -- python tools/loop_sft_train.py --pack $VIEW --entries loopdata/entries \
  --rows loopdata/rows.jsonl --core 24-31 --max-train-passes 3 --steps 600 --out runs/loop-sft
# Studio: the matched no-loop control (same LoRA, data, steps; T = 1)
tools/with_gpu_lock.sh loop-sft-ctl -- python tools/loop_sft_train.py --pack $VIEW --entries loopdata/entries \
  --rows loopdata/rows.jsonl --core 24-31 --max-train-passes 3 --steps 600 --control --out runs/loop-sft-ctl
```

- **Logs** (`log.jsonl`): each step records the sampled depths, CE, KL, the stop penalty, grad norm and the entry gate magnitudes. Every `--val-every` steps a `val` line records held-out NLL at T = 1..max. T = 1 must stay constant: it is the stock model.
- **Watch the gates.** If `entry.p1.gs_absmax` is still near 0 by step 100, the loop isn't being used. Raise `--lr`, as with B20's `--loop-lr-mult`.
- **Resume:** `--resume runs/loop-sft/ckpt/step-NNNNNN`.

## 6. Read it

```sh
python tools/loop_eval.py --pack $VIEW --entries evalset/entries --items evalset/items.jsonl --out runs/loop-sft-eval \
  --control ctl --arm base=base --arm ctl=loop:runs/loop-sft-ctl/ckpt/step-000600 \
  --arm loop_T1=loop:runs/loop-sft/ckpt/step-000600@1 --arm loop_T2=loop:runs/loop-sft/ckpt/step-000600@2 \
  --arm loop_T3=loop:runs/loop-sft/ckpt/step-000600@3 --arm loop_T4=loop:runs/loop-sft/ckpt/step-000600@4
```

- **`loop_T1`** must equal `base` exactly. Anything else is a bug.
- **The loop helps** if `loop_T2`/`loop_T3` beat **`ctl`**, not just base, with a paired p. The control absorbs the "adapters fit the data" effect that inflated looped Qwen v2's in-distribution scores.
- **Depth:** `loop_T3`/`loop_T4` vs `loop_T2` shows whether depth pays here, as it did on AIME/LCB for Qwen v3.

## 7. Caveats

- **Pack revision 1.0.** Entries and references are revision 1.0. sushi's current pack is revision 2.0 (pair-major experts; see LOOP_B20.md section 8).
- **Teacher-forced reads only.** Looped Qwen's real verdicts came from generation on public benchmarks. A DeepSeek equivalent needs a looped decoder. Qwen got one by patching mlx-serve (`patches/mlx-serve-looped-qwen38/looped.zig`), and sushi is an mlx-serve fork, so the same route through its MLX path (`for (0..layers) passLayer`) is the likely next step.
- **Short rows.** Rows are at most about 2k tokens because entries cost about 45 KB per token. That favours direct and low-effort rows, which is where looped Qwen v3 turned direct-mode regressions into wins once KL-on-all was on. Its long-reasoning failure mode (early `</think>` at xhigh) is the risk to watch when thinking rows are added.
