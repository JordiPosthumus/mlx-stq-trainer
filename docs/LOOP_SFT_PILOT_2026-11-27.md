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
| agentic (pending) | ~200 train | ~0.9M | multi-turn rows (branch `multiturn`), curated + decontaminated |

## Evals (teacher-forced, `tools/loop_eval.py`)
| Set | Items | Tokens | Read |
|---|---|---|---|
| `evalset-code` | E1 150 held-out Jackrong (training src_ids + 8-gram near-dups excluded), E2 HumanEval+ 164, MBPP+ 200 | 219k | code NLL, paired |
| `evalset-stop` | E3 39 held-out reasoning prefixes cut at 3,072 tokens (full traces ≥ 4k) | 143k | log P(`</think>`) mid-reasoning (early-stop risk) |
| `evalset` | GSM8K-direct 300 | 23k | retention only |
| agentic held-out (pending) | ~12-23 trajectories | ~0.2-0.45M | NLL per segment (reasoning / tool call / content) |
LiveCodeBench v6 vs all Jackrong prompts: 0 hits (13-gram containment ≥ 0.2).

## Entry production (pack 2.0, `cpu_spec_produce_swap.py`, one chip class per host)
| Host | Work |
|---|---|
| Studio (M1 Ultra) | GSM8K eval, then the odd half of the pilot keys (`chain_pilot.sh`), then agentic |
| M5 Max | after the 2.0 pull: sidecars, then the even half of the pilot, `evalset-code`, `evalset-stop` (`chain_m5.sh`) |
| opentestimony-mini (M4 Pro, FastExt) | `think16k` on a 2.0 boundary-20 view (`/Volumes/FastExt/kforge-mlxtrainer/loop`) |
Entries from the Studio and the mini are synced to the M5's Mover before training.

## Training (M5)
Loop arm first, control only if the loop earns it (pre-registered):
- `tools/loop_sft_train.py --core 24-31 --max-train-passes 3 --gate-lr-mult 20 --lam-stop 0.2 --stop-ce-mask-below 8192`
  over pilot + think16k (+ agentic), steps set from the 10-step timing probe on the longest rows (`--low-mem` /
  `--rows-per-pass 1` if the probe needs it).
- **Go/no-go at step 100:** `loop_gain_by_T["2"]` (val NLL with gates zeroed − trained) ≥ 0.01 nats/token. Below that,
  stop: the loop is not being used and the control is not needed.
- Then the matched control (`--control`, same data/steps/seed), and `loop_eval` with arms base, ctl, loop T1/T2/T3 and
  `loop0` (gates zeroed) T2/T3 on every eval set.

## Benchmarks (after looped decode lands in sushi, branch `loop-dsv41`)
- Per checkpoint: LiveCodeBench v6, 60 medium+hard problems (from one base pilot over the 132), high effort, 32k cap,
  temperature 1.0, one request at a time. Detects only ~14-18 pp.
- Final checkpoint: SWE-bench Verified-mini (50; django + sphinx build natively on arm64), mini-swe-agent, same
  scaffold for every arm. Detects ~15-19 pp.
- Once on base: DeepSWE 10-task seeded subset (amd64 emulation) vs the published 74-77.
- Not runnable here: FrontierCode-AA 2.0 (private tasks); SWE-bench Pro and Terminal-Bench 4.x are impractical
  (amd64-only images, 1-8 h agent timeouts).
