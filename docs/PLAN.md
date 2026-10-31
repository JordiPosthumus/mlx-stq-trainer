# Plan: MLX STQ adapter trainer on the Macs — 2026-10-31 (Phase 0, for adversarial review)

Owner: lead-builder agent (sole owner of the trainer code). Parity reference: a separate parity agent
(`kforge/tools/mac_trainer_parity/`). Source study: `SCOPE_M5_MLX_TRAINER_2026-10-31.md`. Jason approved building it
(09:45) with tests, benchmarks and adversarial review after every phase.

## 1. Goal and success criteria (Jason 09:55: the Mac does NOT have to beat the 3090)
Train DeepSeek-V4.1-Flash-1017 STQ 1.75bpw LoRA adapters on Macs from pre-cached frozen-prefix entries, so the training
jobs (sweep arms, RFT2, expert-iteration rounds) run on hardware we control, while the M5 Max keeps generating.

**Success = (a) correctness AND (b) usefulness.**
- (a) Correctness:
  - parity with the PyTorch dsv41 trainer within the tolerances in §5 (per op, per layer, per-row NLL, gradients);
  - an 8-step side-by-side training run from the same init that matches the PyTorch run;
  - adapters exported from the Mac trainer pass sushi `gate_zero` (KLD 0) and `gate_faithful` (retention ~1).
- (b) Usefulness:
  - throughput measured in matched units (§6) on each Mac;
  - the combined daily throughput of the available Macs vs the 3090's EFFECTIVE throughput. The Macs are: mini M4 Pro
    24 GB, 2x M5 Pro 24 GB, the M5 Max when it is not generating, the Studio when free. The 3090's effective throughput
    is s/unit x the hours its borrowed 2-4 h windows actually give us;
  - each 24 GB Mac must finish one sweep arm or one training job overnight (<= 10 h wall).
  - **Target (Jason, clarification):** the combined matched-unit throughput of the available Macs must be >= the
    3090's throughput. "Faster is better but equal in aggregate is still usable." Per-Mac speed is a bonus: it is
    still optimised, because it shortens rounds. Every benchmark report gives both per-Mac and aggregate numbers.
- **Stop only if** parity cannot be reached, or a single job cannot fit or finish overnight on a 24 GB Mac.

## 2. Architecture
- **Tree:** `~/experiments/mlx-stq-trainer` (git, local commits only; base commit `3a32cd4` = exl3_mlx imported from
  `exl3-qlora` 4bc2634a, with artifacts and reports excluded; `6052edf` pins mlx 0.32.4). The package stays
  `exl3_mlx`, extended with STQ.
- **What it reuses from exl3_mlx:**
  - prefix disk format `exl3-frozen-prefix-disk-v1` and its reader (the format the 3090 producer also writes);
  - sample_indices/shuffle (seed 8);
  - LoRA plumbing, adapter export and the SFT/DPO losses;
  - sparse attention / indexer / hyper-connection modules (DeepSeek-V4.1 port), checkpointing and recompute.
- **New modules:**
  - `stq.py`: decode-to-dense Metal kernel for every admitted (codebook, window, rate n). It covers routed experts
    (pair1 w16, n in {24,26,32,40}) and the trunk (spec1 w15 k6). It builds the LUT from the table digest, and it
    ports `dsv41/stq.py` without copying sushi code.
  - `stq_pack.py`: reads ONLY the trained layers' files and the globals (final norm + lm_head) from the sushi pack.
    It handles rate groups and router order (`expert_bank`), and trunk banks from model-trunk-NN.
  - `stq_linear.py`: frozen STQ linear with a custom VJP (route B: dx = suh·H(H(dy·svh)·Mᵀ)). fp16/bf16 GEMM with fp32
    accumulation, whichever passes parity.
  - `moe_stq.py`: batched routed-expert visits. One expert's banks are decoded once per visit and reused for forward,
    recompute and backward within the visit. It streams one layer's expert banks at a time (24 GB plan, §7).
  - `prefix_reader`: accepts producer `dsv41-cuda` entries with the STQ binding, so 3090-built caches can be copied
    to a Mac and used unchanged.
  - `jobs/`: a per-host job queue (one JSON job file = one arm / training run). It provides resumable checkpoints,
    the gpu-lock, load1 logging, a stop file and a heartbeat.
- **LoRA sites:**
  - v140: wq_a, wo_b (RFT1 layout);
  - wide sites matching `~/experiments/dsv41-wide/dsv41/wide.py` and the new sushi build: wq_a, wq_b, wkv, wo_a (8
    groups), wo_b, shexp w1/w3/w2;
  - routed per-expert sites only if sushi serves them later.
  - Names and tensor layout are identical to the PyTorch adapter so sushi loads both.
- **Many small Macs:**
  - Unit of work = one job: one sweep arm, one training run, or one probe pass.
  - Independent jobs run per host with no gradient sync. Data-parallel sharding of one run, with a gradient all-reduce
    over ssh/files per step, is a later option only if one job is too slow overnight.
  - Every job is resumable from its newest checkpoint (adapter + Adam state + cursor + RNG). A killed or slept laptop
    loses at most one checkpoint interval.

## 3. Phases and exit criteria (adversarial review after each; findings fixed before the next)
| phase | content | exit criteria |
|---|---|---|
| P0 (this) | plan, tree, mini venv | reviewed plan; tree builds; inherited suite collects on the mini |
| P1 | STQ decode, pack loader (trained layers + globals), frozen STQ linear + VJP, LoRA sites, STQ prefix reader, one full suffix forward from a real 3090 entry | T1-T5 green; suffix forward on a real entry matches PyTorch (T6) |
| P2 | backward through the suffix, chunked CE, SFT + DPO losses, checkpointing/streaming for 24 GB, speed work (batched visits, mx.compile), per-host job queue | T7-T9 green; benchmarks B1-B4 measured on every available Mac; one overnight-sized job finished on a 24 GB Mac |
| P3 | MLX prefix producer (layer-major, per-row group-1 forwards), O12 parity vs the 3090 producer | T11 green; rows/h measured |
| P4 | adapter export + sushi gate_zero/gate_faithful on Mac-trained adapters; sweep-driver integration | T10 green; one sweep arm trained on a Mac matches its 3090 counterpart's probe readout within seed noise |

Out of scope until P3/P4 or later: the MLX cache builder (P3), sushi's prefix export (Zig; optional), routed
per-expert LoRA in sushi, data-parallel sync, DPO reference-logprob caching beyond what the PyTorch trainer does.

## 4. Test plan (pytest, CI-style, runnable on the mini; GPU tests marked, CPU tests run anywhere)
Each check gets a test that fails red on a planted defect before it passes green.
- **T1. Decode is bit-exact.**
  - Our Metal decode vs the host reference decoder (`dsv41/stq.py` decode_ref, itself bit-exact with sushi's host
    decode), compared as fp16 bits.
  - Coverage: every rate group at each trained layer, the trunk spec1 w15, and edge shapes (odd tile counts, the last
    column tile).
  - Fixtures: small real banks cut from the pack (layer 36: one expert per rate group + one trunk projection) plus
    synthetic banks with random bitstreams for all rates.
- **T2. LUT/table digest:** the generated LUT matches `table_digest` and the config's digest (c089b4eb for pair1).
  Decoding refuses an unknown codebook.
- **T3. Per-op forward parity vs PyTorch-CPU reference tensors** from the parity agent, for: frozen STQ linear,
  routed MoE (router frozen, top-6/384 replay), shared expert, attention projections, sparse attention + indexer
  selection, hyper-connections, final norm + head. Tolerances in §5.
- **T4. Backward is exact.**
  - Each custom VJP must match autodiff of the dense formula exactly, or within fp32 sum-order tolerance.
  - Finite differences on random directions in fp32 (as the wide tree does).
  - Gradient checks for the LoRA A/B params at every site.
- **T5. Prefix reader:**
  - reads a real 3090 STQ entry (binding + checksums) and refuses on a hash/binding mismatch or a truncated file;
  - group-1 vs grouped entries are refused for probes by the same ledger rule as stage4 (O12).
- **T6. Layer parity vs the PyTorch suffix on identical inputs** (same prefix entry, same adapter init, same rows):
  - per-layer hidden-state rel err;
  - per-row NLL |d| <= 0.01 nats/tok and per-token |d| <= 0.5 (the O12 rule);
  - logits KL within the 10-27 parity band (<= 0.0077);
  - LoRA grads cos >= 0.999 and rel norm diff <= 1e-2.
- **T7. Loss functions:** SFT == sft-as-dpo-with-tiny-beta up to the known ln2 offset (as on the 3090, LOG 10-29
  10:51). DPO margins match the PyTorch implementation on fixed logprobs.
- **T8. 8-step side-by-side from the same init** (same rows, order, lr, seed):
  - loss curve within 1% per step;
  - adapter weights cos >= 0.999 at step 8;
  - probe NLL on 4 held-out rows within 0.005 nats/tok.
- **T9. Resume:** kill at a random point and resume; the result is bit-identical to an uninterrupted run (same RNG and
  cursor). The stop file and heartbeat work.
- **T10. Sushi gates** on a Mac-trained adapter (Studio, gpu-lock): gate_zero KLD 0 with B=0, and gate_faithful
  retention in [0.9, 1.1] (as gate-rft1s81.md).
- **T11. (P3) MLX producer parity** vs 3090 entries on the same rows: the O12 rule (row-mean and per-token).
- **Hygiene:**
  - the inherited exl3_mlx suite stays collectable (1,040 tests collect on the mini);
  - EXL3-only tests are marked, not deleted;
  - no test writes outside a tmp dir.

## 5. Tolerances (agreed with the parity agent; changes need a reason in the PR text)
| check | tolerance |
|---|---|
| decode | bit-exact (fp16 bits) |
| frozen linear fp32 | max rel err <= 1e-5 |
| frozen linear fp16 compute | max rel err <= 2e-3 |
| per-layer hidden state | rel err <= 1e-3 (fp32), <= 1e-2 (fp16/bf16 compute) |
| per-row NLL | \|d\| <= 0.01 nats/tok; per-token \|d\| <= 0.5 |
| logits KL | <= 0.0077 |
| grads | cos >= 0.999 |
| FD | rel err <= 1e-3 |

## 6. Benchmark plan (matched units, never raw s/step across trainers)
**Units.** Every number is reported as:
- seconds per sequence forward+backward;
- seconds per 1k processed tokens (prompt + answer through the trained layers and head);
- seconds per 1k supervised (loss) tokens.

**Metadata recorded with every number:**
- SFT vs DPO: sequences per pair, and whether there is a reference pass or cached reference logprobs;
- sequence-length distribution (median / max), micro-batch and accumulation;
- warm vs cold prefix cache, layer span, rank, sites;
- MLX version, host, load1 before and after (LEARNINGS P12; retime if load1 > 3 or a daemon is >50% CPU);
- peak memory (`mx.get_peak_memory`, RSS).

**Primary comparison = identical rows on both trainers.**
- The day-1 sweep arm C0r16 is the matched target: r16 wq_a/wo_b, L36-39, --sft-only, 48 steps x 2 rows of the
  frozen sweep set MANIFEST 61d2acd4. Its rows are cached at b36 group-1 in `~/prefix-stq-sweep36` on the 3090.
- When the 3090 runs C0r16, its per-step log gives the 3090 side. The same cache entries are copied to a Mac
  (~0.134 GiB/row) and the Mac runs the identical steps.
- Until then, the provisional 3090 baseline is re-expressed from what was measured (table below).

**3090 numbers re-expressed in matched units** (row stats computed from the files):
| run | what a step is | 3090 | units |
|---|---|---|---|
| RFT1 (STQ, --sft-only: chosen row only; the shadow is ignored and there is no reference pass — LOG 10-29 10:51, 2.1x faster than sft-as-dpo) | 8 sequences fwd+bwd; RFT1 rows: processed median 3234 / mean 3388 / max 9513 tok, supervised median 1602 / mean 1758; step 1 had 16.9k supervised | 210 s (step 1, LOG 10-29 19:37) | ~26 s/sequence; ~12.4 s per 1k supervised (step 1); ~7.7 s per 1k processed at the mean row (step 1's processed count is not logged: est. ~32k → ~6.5 s/1k) |
| DPO7 (EXL3 3.0bpw, DPO: chosen + rejected trained, reference passes) | 8 pairs = 16 trained sequences + reference forwards; chosen processed median 3874 / mean 4021, rejected mean 3994; supervised mean 1962 | 8-9 min (LOG 10-22 12:25) | ~32 s per trained sequence; ~7.9 s per 1k processed (trained rows) |
| DPO7 on the M5 (old exl3-qlora, same job) | same | ~66 min | ~250 s per trained sequence; ~62 s per 1k processed: 7.8x the 3090, matched job (but DPO work, not SFT) |

**SCOPE estimates re-derived in matched units.** SCOPE assumed 8 x 2.5k = 20k processed tokens per step; RFT1 steps
are ~27-32k processed.
| host | SCOPE s/step (20k processed) | s per 1k processed | vs 3090 RFT1 (6.5-7.7 s/1k) |
|---|---|---|---|
| M5 Max | 9-14 | 0.45-0.70 | 9-17x |
| M5 Max (pessimistic) | 25-30 | 1.25-1.5 | 4-6x |
| M5 Pro 24 GB | 20-35 (incl. streaming) | 1.0-1.75 | 4-8x |
| mini M4 Pro | 40-50 | 2.0-2.5 | 2.6-3.9x |

So the earlier "210 vs 9-14 s ≈ 15-23x" overstated the M5 Max by ~1.4x, because the 3090 step had more tokens.
Matched, the estimate is 9-17x, pessimistic 4-6x. All of these are kernel-derived estimates until B2 measures them.

**Benchmarks:**
- **B1. Kernel-level:** decode per matrix, frozen linear fwd+bwd, one expert visit, sparse attention fwd+bwd at 2k/4k/6k
  tokens.
- **B2. Step-level, warm cache, SFT,** on C0r16's identical rows; also r128 C2 sites; and L32-39 (needs b32 entries,
  later).
- **B3. Peak memory** at 6k-token rows, micro-batch 1 and 2, r16 and r128, with streaming on and off.
- **B4. Overnight job:** one full C0r16 arm (48 steps + probes at step 0/24/48) end to end on a 24 GB Mac. Record
  wall time, checkpoints and resume.
- **B5. DPO step** (chosen + rejected + reference) on DPO7-shaped rows, so DPO jobs have their own matched number.

**Hosts:**
- mini: always, with load recorded;
- M5 Pro MacBooks: when Jason brings them online;
- M5 Max: only in a single gpu-lock turn between queue steps, and never during generation;
- Studio: only when free, under its gpu-lock.

**Throughput comparison** (reported per Mac AND aggregate; target aggregate >= 3090):
- Per Mac: matched units/h on the identical rows.
- Aggregate: sum over the Macs available for training of (matched units/h x hours available per day).
- 3090: units/h, and also units/h x its effective hours per day, taken from the LOG window history 10-27..10-31.
- Both are compared at peak (units/h) and effective (units/day). The usefulness target is aggregate >= 3090 on
  units/h.

## 7. Memory plan for 24 GB Macs
The mini reports a 21.5 GiB recommended working set (`mx.device_info`), more than SCOPE's 16-18 GB assumption.
- **Resident:**
  - trunk L36-39 (STQ k6): ~0.36 GB;
  - final norm + lm_head: ~1.3 GB;
  - adapter + grads + Adam: r16 ~0 GB, r128 ~1.2 GB;
  - checkpointed boundary/inter-layer h for one micro-batch at 6k: ~1.2 GB.
- **Streamed:**
  - one layer's routed expert banks at a time (~3.0 GB), plus a one-layer prefetch (~3.0 GB);
  - expert decode working set: one expert, ~71 MB fp16.
- **Working set:** one layer's recompute + backward at 6k: q/kv/wq_b outputs, chunked sparse attention, chunked CE over
  the 129k vocab: ~3-5 GB.
- **Budget:** ~9-15 GB peak at L36-39, micro-batch 1. Batch 8 = gradient accumulation over micro-batches. Wider spans
  add ~0.25 GB per layer of checkpoints.
- **SSD reads:** ~25 GB per 8-row step at L36-39, overlapped with compute.
- **Disk:** the mini has ~29 GB free. That holds the trained layers' banks (L36-39 ≈ 12 GB) or the prefix entries for
  one arm (48 rows ≈ 6.4 GB), not both plus probes. Jason's external storage, when mounted, is used for the pack
  subset and caches. B3 checks the plan.

## 8. Coordination
- **Parity agent:** owns `kforge/tools/mac_trainer_parity/` (PyTorch-CPU reference on the Studio).
  - Proposed exchange format: one `.safetensors` file per case (named tensors `in.*`, `out.*`, `grad.*`) plus
    `case.json`. case.json holds: layer span, sites, rank, seed, dtype, prefix entry sha, row ids, PyTorch tree sha
    (`dsv41-wide` SOURCE_SHA256), and tolerances.
  - Cases from small to large: one STQ linear, one expert, one MoE layer, attention, one full layer, the suffix +
    head on 2 real rows.
  - The README in that dir is the agreement. I propose it there only if the dir does not exist yet; afterwards the
    parity agent owns it.
- **Hosts and rules:**
  - Never touch the Studio/M5 serving worktrees, queues or the 3090 (offline).
  - CPU-heavy work holds the host gpu-lock or runs on the mini (P12).
  - No cloud, no pushes. LOG.md entries carry real timestamps.

## 9. Risks
- **Implementation efficiency:** the old port ran ~15x below its own kernels. B1/B2 are measured before anything
  depends on them.
- **Sparse attention / indexer backward cost** at 6k tokens.
- **fp16 compute failing parity:** fall back to fp32 at ~1.2x cost.
- **3090 entries carry producer-specific numerics** (O12 grouped vs group-1): the Mac trainer reads them as-is, so T6
  compares on the same entries.
- **Laptops sleep or close:** resumable jobs, heartbeat, and the job queue re-queues stale jobs.
- **Mini background daemons** (screentimed/searchpartyd at ~100% CPU): load is recorded, contended timings are
  retimed, and correctness is unaffected.
- **Disk on the mini:** see §7.
- **MLX version drift between hosts:** pin 0.32.4 everywhere and record the version in every benchmark.
- **Concurrent edits:** the trainer tree has one owner (me). Parity and reviewers read only.
