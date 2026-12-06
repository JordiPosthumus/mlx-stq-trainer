# DeepSeek-V4.1-Flash Open-Channel `v41-000060` Training Recipe & Provenance

This document records the exact, scrubbed training configuration and donor lineage that produced **`v41-000060`** (`sliderforthewin/Looped-DeepSeek-V4.1-Flash`, repo root & `checkpoints/v41-000060/`), reconstructed directly from the archived checkpoint `state.json` and `loop/loop_config.json`.

---

## 1. Published Checkpoint Digests

| Field | Value |
|---|---|
| **Adapter** | `v41-000060` (step `60` of `v41_graft60`) |
| **Trainer Format** | `exl3-mlx-dsv41-loop-v1` (exported to `sushi-dsv41-loop-v1`) |
| **`loop_sha256`** | `4df321ddbe3f004cf02ac99736d671f8c725e2a264f2c6161e825a4f1a630d49` |
| **`optimizer_sha256`** | `6d0cfd2693bcd3308ddc38f6d17d8cba8f50de86d4bd7325c5a6ecb9ea02f484` |
| **`rows_digest`** | `a25af18714619fd54309bfa8d1283bbbdd61506dfd7806bf19be37dfcb50b4d9` |
| **`entry_sha256`** *(exported)* | `43b2cfce02f110b6c94ccb67b1bae4610973c45cc4c176c4ae0c6c627c8df251` |
| **`core/adapter_sha256`** *(exported)* | `c9e819bbc5da53267afc221b971edd38e34d9fa1f6a49cbbb48f27ea54c1facd` |
| **`coda/adapter_sha256`** *(exported)* | `83e16cf07321d0af1a066a51c054f05f4cdd4d52ac6a8dcf9422a08eb7227cd2` |

---

## 2. Two-Donor Graft Lineage

`v41-000060` is a 60-step Open-Channel graft initialized from two donor checkpoints:

1. **LoRA Donor (`--warmstart-loop`):** `r5a_mxfp4/step-000300` (published as `checkpoints/r5a-000300/`; `rows_digest = bfc473c8f9d5d8a01568eaefaacfebeede10da2c3ab12137d8f0c0de24bc0d0a`).
   - Loaded Core LoRAs (`L24–35`) and Coda LoRAs (`L36–37`); **skipped/froze `L38–39`** (`--coda-lora-layers 2`) to protect `lm_head` and `</think>` termination.
2. **Entry Donor (`--warmstart-entry`):** `v4_clean180/step-000045` (step 45 of a Phase-A clean Open-Channel run with pre-aligned `mHC` convex workspace entries).
   - Clamped at load time with `--warmstart-entry-min-gs 0.05` (`p1` and `p2` initial `tanh(gs)` mean `= 0.050`).

> **Note on `delta_rms_match`:** In `v41-000060`, `delta_rms_match` is **`false`** (unlike Qwen v4 Open-Channel). The entry update is `x = a + tanh(gs) * (rms_match(rms_norm(s), a) - a) + gm * (concat[rms_norm(s), rms_norm(a)] @ A @ B)` with per-stream tied `gs >= 0`.

---

## 3. Exact `tools/loop_sft_train.py` Launch Command

```bash
python tools/loop_sft_train.py \
  --model-dir <DEEPSEEK_V41_MXFP4_DIR> \
  --entries-dir <BOUNDARY20_ENTRIES_DIR> \
  --rows <TRAIN_ROWS_JSONL> \
  --val-rows 40 \
  --out <OUT_DIR> \
  --core 24-35 \
  --coda-lora-layers 2 \
  --entry-rank 128 \
  --lora-rank 16 \
  --b-init-scale 12.0 \
  --scale 2.0 \
  --steps 60 \
  --rows-per-step 2 \
  --rows-per-pass 2 \
  --pass-tokens 24576 \
  --max-train-passes 3 \
  --t2-prob 0.35 \
  --ret-frac 0.25 \
  --indep-cursors \
  --lr 2e-4 \
  --gate-lr-mult 25.0 \
  --gm-lr-mult 12.0 \
  --lora-lr 1.5e-5 \
  --wd 0.01 \
  --warmup-frac 0.10 \
  --min-lr-ratio 0.10 \
  --clip 1.0 \
  --lam-kl 0.1 \
  --kl-on-all \
  --kl-window 256 \
  --kl-topk 128 \
  --kl-stride 64 \
  --lam-stop 0.0 \
  --long-row-tokens 24576 \
  --long-row-max-passes 2 \
  --tie-stream-gates \
  --anchor-dropout 0.35 \
  --partial-anchor-dropout \
  --cot-elision-prob 0.35 \
  --cot-elision-frac 0.20 \
  --prog-margin-w 1.0 \
  --prog-margin-d1 0.05 \
  --prog-margin-prev 0.025 \
  --warmstart-loop <R5A_STEP_000300_DIR> \
  --warmstart-entry <V4_CLEAN180_STEP_000045_DIR> \
  --warmstart-entry-min-gs 0.05 \
  --seed 42
```

*(The original `v41-000060` run used `--seed 0`. New reproductions should use a non-zero `--seed` such as `42`; as of `add27e3`, `drop_rng` is also explicitly offset from `plan`'s RNG at `--seed 0`.)*

---

## 4. Reference `R5-A@300` Base Donor Settings (`ckpts/r5a_mxfp4/step-000300`)

| Parameter | `r5a-000300` | `v41-000060` |
|---|---|---|
| `core` / `coda_lora_layers` | `24–35` / `4` (`L36–39`) | `24–35` / `2` (`L36–37`, `L38–39` frozen) |
| `steps` | `300` | `60` (graft) |
| `t2_prob` (`T=3` share) | `0.65` (`35%` `T=3`) | `0.35` (`65%` `T=3`) |
| `lr` / `gate_lr_mult` / `lora_lr` | `1e-4` / `20.0` / `3e-5` | `2e-4` / `25.0` (`gm` `12.0`) / `1.5e-5` |
| `lam_stop` / `guard_eos` | `0.2` / `true` (`stop_ce_mask_below=8192`) | `0.0` / `false` (`L38–39` frozen instead) |
| `prog_margin_w` / `anchor_dropout` / `cot_elision` | off | `1.0` / `0.35` (partial) / `0.35` (`0.20` frac) |
