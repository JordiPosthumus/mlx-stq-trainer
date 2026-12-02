# Looped DeepSeek-V4.1-Flash-1017 (`R5-A@300`) — Complete `2 × 2` Full-Precision & `1.75-bpw` STQ Scoreboard (2026-12-01)

This document records the completed **Full-Precision (`MXFP4` MoE + `FP8` MLA KV cache on `vLLM` + `dsv41_loop`) `2 × 2` evaluation grid** (`{loop=2, loop=3} × {LoopCD off, LoopCD ω=0.3}`) and **Apple Silicon `1.75-bpw` STQ (`sushi`) evaluations** for **`R5-A@300`** (`300` official `MXFP4` SFT steps over 12 core layers `L24–35` + coda `L36–39` on a single GPU, `< \$50`) and **`R4-B'@200`**, companion to [`docs/LOOP_PROGRESS_2026-11-30.md`](LOOP_PROGRESS_2026-11-30.md) and [`docs/CUDA_MXFP4_TRAINING_ACCELERATION.md`](CUDA_MXFP4_TRAINING_ACCELERATION.md).

---

## 1. Complete Full-Precision `2 × 2` Grid (`--effort high`, `max_tokens=32,768`, `concurrency=33`)

Evaluated across two `4× NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB × 4 = 384 GB VRAM, 702 GB cgroup RAM)` RunPod instances (`pfz3vkdy4d7zfq` and `txs9pvs6g4vldv`, both confirmed `DELETE HTTP 204` → `GET 404`):

| Arm | Host & Hardware | `all33` (`33`) | `smoke4` (`4`) | `lcb_v6_20` (`20`) | `R13` Hard (`13`) | Mean Tok *(Passed Tok)* | `1-Seq` / Batch `tok/s` | Batch Wall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Stock `1.75-bpw` STQ (`T=1`)** | `MacStudio-2` *(M1 Ultra 128GB, `sushi`)* | `19/33` (`57.6%`) | `1/4` (`25.0%`) | `15/20` (`75.0%`) | `4/13` (`30.8%`) | `~20,500` | `14–18` / — | — |
| **`R5-A@250` `1.75-bpw` STQ `loop=2 + LoopCD` (`ω=0.3`)** | `M5 Max` *(128GB MacBook Pro, `sushi`)* | **`25/33` (`75.8%`)** | **`4/4` (`100.0%`)** | **`15/20` (`75.0%`)** | **`7/13` (`53.8%`)** | **`17,324`** | `~22–24` / — | — |
| **Stock Full-Precision (`T=1`)** | `api.deepinfra.com` *(`MXFP4/BF16`)* | `25/33` (`75.8%`) | `4/4` (`100.0%`) | `15/20` (`75.0%`) | `8/13` (`61.5%`) | `16,979` | `~105` / — | — |
| **`R5-A@300` FP `loop=2` (`ω=0`)** | `pfz3vkdy4d7zfq` *(`4× RTX PRO 6000`)* | **`28/33` (`84.8%`)** | **`4/4` (`100.0%`)** | **`16/20` (`80.0%`)** | **`11/13` (`84.6%`)** | **`12,436`** *(`10,270`)* | **`10.0`** / **`126.1`** | **`54.2m`** |
| **`R5-A@300` FP `loop=2 + LoopCD` (`ω=0.3`)** | `pfz3vkdy4d7zfq` *(`4× RTX PRO 6000`)* | **`27/33` (`81.8%`)** | **`4/4` (`100.0%`)** | **`16/20` (`80.0%`)** | **`9/13` (`69.2%`)** | **`11,953`** *(**`8,898`**)* | `9.1` / `~95` | `~96.5m` *(2 waves)* |
| **`R5-A@300` FP `loop=3` (`ω=0`)** | `txs9pvs6g4vldv` *(`4× RTX PRO 6000`)* | **`27/33` (`81.8%`)** | **`4/4` (`100.0%`)** | **`16/20` (`80.0%`)** | **`9/13` (`69.2%`)** | `13,997` *(`11,186`)* | `6.2` / `87.5` | `88.0m` |
| **`R5-A@300` FP `loop=3 + LoopCD` (`ω=0.3`)** | `txs9pvs6g4vldv` *(`4× RTX PRO 6000`)* | **`25/32` (`78.1%`)** *(vs FP `24/32` `75.0%`)* | **`4/4` (`100.0%`)** | **`16/20` (`80.0%`)** | `7/12` (`58.3%`) | `13,003` *(`9,203`)* | `5.4` / `47.4` | `100.6m` |

### Key Findings
1. **Unanimous `4 / 4` Grid Lift Over Stock Full-Precision:** Every configuration in `{loop=2, loop=3} × {ω=0, ω=0.3}` outperformed Stock Full-Precision on `all33` (`+3.1` to **`+9.1 pp`**) and `lcb_v6_20` (`75.0% → 80.0%`), swept `smoke4` `4/4` (`100%`), and reduced completion tokens by **`17.6%–29.6%`**.
2. **`loop=2` (`ω=0`) Pareto-Dominates `loop=1` in Both Accuracy (`+9.1 pp`) and Net Compute per Question (`~5%` Fewer Layer-Passes):**
   - `loop=2` runs `52` layer-passes per token vs. `40` (`L24–35` run twice, `+30%` layers) while generating `0.732×` as many tokens (`12,436` vs. `16,979`), yielding `0.732 × 1.30 = 0.95×` total layer-passes per question (finishing all 33 concurrent problems in `54.2 min` at `126.1` batch `tok/s`).
   - On Hard `R13`, `loop=2` jumped **`+23.1 pp` (`8/13 → 11/13`) with zero losses** against Stock FP (`+3770`, `+arc194_b`, `+abc389_g`).
3. **Zero-Shot Cross-Precision Rescue on `1.75-bpw` STQ (`sushi`, Apple Silicon) — Exact `all33` Parity With Stock Cloud Full Precision (`75.8%`):**
   - While `R4-B'@200` (trained on `1.75-bpw` STQ) lifted `all33` to `22/33` (`66.7%` strict / `69.7%` lenient), `R5-A@250` (trained purely on cloud `MXFP4`) transferred zero-shot to `1.75-bpw` STQ and — with **`LoopCD (ω=0.3)`** — jumped **`+18.2 pp` across `all33` (`19/33 → 25/33`, `57.6% → 75.8%`, `17,324` mean tokens)**, matching **Stock Cloud Full Precision (`25/33 = 75.8%`)** across the full 33-problem benchmark (`smoke4`: **`4/4` `100%`**, `lcb_v6_20`: **`15/20` `75.0%`**, `R13`: **`7/13` `53.8%` vs `4/13` `30.8%`**) on an M5 Max laptop (`~24 tok/s`, `\$0`).

---

## 2. Cloud Pod Cleanup & Ledger

- `pfz3vkdy4d7zfq` (`4× RTX PRO 6000`, `\$10.76/h`): `179 min` = **`\$32.10`**, confirmed `DELETE HTTP 204` + `GET 404` (`11:30:58 PST`).
- `txs9pvs6g4vldv` (`4× RTX PRO 6000`, `\$10.76/h`): `219 min` = **`\$39.27`**, confirmed `DELETE HTTP 204` + `GET 404` (`12:52:56 PST`).
- **Active Cloud Pods:** `0` (`0 / 8` GPUs).
