# CUDA Training Acceleration for Looped DeepSeek-V4.1-Flash-1017 (`MXFP4` + Fused `gather_qmm`)

**Handoff summary for another session.** All code changes below are committed and pushed on `main` (through commit `f6dff07`) and verified with `25/25` unit tests (`tests/test_qmm_moe.py` + `tests/test_loop.py`) plus live NVIDIA Blackwell (`RTX PRO 6000`, `96 GB`, `SM120`) benchmarks.

---

## 1. Root Cause: Why `mlx-stq-trainer` Crawled on CUDA (`6–12 min/step`, `~15%` GPU)

Live profiling of `tools/loop_sft_train.py` on an `H200` (`141 GB` VRAM) training `1.75-bpw` STQ layers `21..39` exposed the exact bottleneck:

| Operation (per layer, `384` routed experts) | H200 (`1.75-bpw` STQ) | Share of runtime |
|---|---:|---:|
| Disk / page-cache read (`384` experts) | `2.2s` | `9%` |
| **`stq.decode` (`384` serial `mx.array` + CUDA decode + syncs)** | **`20.8s`** | **`85%`** |
| Forward MoE GEMMs | `0.8s` | `3%` |
| Backward MoE GEMMs | `0.8s` | `3%` |
| **Total routed MoE per layer** | **`24.6s / layer`** | **`100%`** |

1. **Serial STQ decode wall:** `mlx-stq-trainer` was built for unified-memory Macs (`M5 Max` runs `~3.5–3.8 min/step` with zero PCIe copies). On CUDA (`mlx[cuda12]==0.32.4`), calling `mx.array(t)` + `stq.decode()` + `ev()` one expert at a time (`384` times/layer) across `cudaMallocManaged` + Hadamard rotations burned `20.8s/layer`.
2. **LRU VRAM cache thrashing (Bélády's anomaly):** All `19` consumer layers (`21..39`) decoded in `fp16` take `~517 GB` (`12` looped core layers `24..35` = `~326 GB`), exceeding `141 GB` H200 VRAM and giving ~0% cache hit rate across layer loops.
3. **Hidden container cgroup RAM limits:** On RunPod single-GPU pods, `free -g` reports the 8-GPU host's RAM (`1.5–2.2 TB`), while the container's actual cgroup cap (`/sys/fs/cgroup/memory.max`) is **`175–263 GB`** — causing silent `SIGKILL` OOMs if host caches or safetensors file page cache exceed container quota.

---

## 2. What We Built to Accelerate Training (Up to `95×` Faster MoE)

### 2.1 Fused `mx.gather_qmm` MoE + Official `DeepSeek-V4.1-Flash-1017` `MXFP4/MXFP8` Loader
**Files:**
- `src/exl3_mlx/qmm_moe.py` (new)
- `src/exl3_mlx/block.py` (opt-in QMM MoE dispatch in `Layer.forward` / `Layer.backward` / `_moe_forward` / `_moe_backward`)
- `src/exl3_mlx/prefix/layers.py` (passes `idxs=idxs` into `layer._moe_forward` so frozen spec layer `20` also uses QMM)
- `src/exl3_mlx/stqtrain.py` (auto-detects official HF `model.safetensors.index.json` checkpoints in `Model.__init__`)
- `tests/test_qmm_moe.py` (8 parity + end-to-end tests, verified on both Apple Metal and NVIDIA Blackwell CUDA)

**How it works:**
1. **Only consumer layers `20..39` + `head/norm` are needed** (zero Engram, zero layers `0..19` when training from boundary-20 entries):
   - In official **`deepseek-ai/DeepSeek-V4.1-Flash-1017`**, layers `20..39` + `head.weight` + `norm.weight` live in **only 21 shards** (`model-00023-of-00048.safetensors` .. `model-00043-of-00048.safetensors`), totaling **`139 GiB` (`149.15 GB`)** — downloads from HF in **~75–135 seconds**.
   - Routed experts (`layers.{L}.ffn.experts.{0..383}.w{1,3,2}.{weight,scale}`) are stored as standard OCP **`MXFP4`** (`I8` packed low-nibble-first bytes viewed directly as `uint32` + `F8_E8M0` `uint8` scales) — **`7.22 GB / layer`** (`86.6 GB` for all `12` core layers `24..35`, `137.2 GB` for all `19` consumer layers `21..39`).
   - Dense trunks (`attn.*`, `ffn.shared_experts.*`) are block-`[32, 32]` `F8_E4M3` + `F8_E8M0`, dequantized once on load via `dequant_block_fp8()` using MLX's native `mx.dequantize(..., group_size=32, bits=8, mode="mxfp8", dtype=mx.bfloat16)` (`diff = 0.0` vs IEEE/OCP reference). `wo_a` (`[8192, 4096]`) is split across `o_groups = 8` into eight `[1024, 4096]` `DenseLinear`s.
2. **Sorted fused `mx.gather_qmm` forward + exact `mx.vjp` backward (`QMMExpertBank`):**
   - Replaces the 384-iteration serial Python loop with **3 single sorted `mx.gather_qmm(..., transpose=True, sorted_indices=True, group_size=32, bits=4, mode="mxfp4")` calls per token chunk** (`w1`, `w3`, `w2`).
   - Backward uses native `mx.vjp` over the exact same token-chunked forward (`EXL3_QMM_TOKEN_CHUNK=2048`), producing exact `dx` and `dw` in `fp32` with `< 1 GB` activation peak.
   - Supports per-layer VRAM vs host-RAM pinning (`EXL3_QMM_PIN_LAYERS`, e.g., `"24-29"`, `"24-35"`, `"all"`). Host-pinned layers (`pin_gpu=False`) keep stacked `MXFP4` numpy buffers (`7.22 GB/layer`) in host RAM and transfer cleanly on demand (bitwise identical to GPU-pinned).
3. **Also supports on-the-fly STQ -> QMM conversion (`EXL3_QMM_MOE=affine3|affine4|mxfp4`):**
   - For existing `1.75-bpw` STQ packs, `QMMExpertBank.from_stq_layer` converts STQ weights (`stq_to_dense_t`, exact `H128 @ M @ H128`) once into stacked `QMM` banks (`affine3` = `5.26 GB/layer` -> all 12 core layers = `63 GB` in VRAM + 7 non-core in `37 GB` host RAM).

### 2.2 Sequential 64 MB Shard Loader + `POSIX_FADV_DONTNEED` (`f6dff07`)
- `_SafetensorIndex` in `src/exl3_mlx/qmm_moe.py` reads each `7.4 GB` shard sequentially in `64 MB` chunks into a 2-shard LRU `bytearray` and immediately calls `os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)`.
- **Impact:**
  - Avoids `2,304` random FUSE/overlay `open/pread` syscalls per layer (drops layer load from `64–78s/layer` down to **`1–4s/layer`** for in-cache shards).
  - Immediately evicts the `139 GB` safetensors file page cache from container cgroup RAM so all 20 layers load cleanly inside a `175 GB` container (`cgroupRAM = 147 / 175 GB`, zero OOM).

### 2.3 CUDA Chunk Scaling & Optional Attention-Side Caching
- Scale default chunk sizes for high-VRAM CUDA GPUs (applied cleanly in test/run scripts):
  - `block.py`: `query_chunk=128` (from `16`), `token_chunk=4096` (from `1024`), `expert_chunk=32` (from `8`)
  - `sparse.py`: `query_chunk=128` (from `16`)
  - `loop.py`: `head_ce_kl(..., chunk=256)` (from `32`)
- `tools/loop_sft_train.py`: opt-in `EXL3_KEEP_ATTN_SIDE=1` (skips backward attention recompute when VRAM has >= 40 GB headroom; keep `0` on `96 GB` GPUs so activations stay inside VRAM).
- `src/exl3_mlx/block.py`: opt-in cgroup-safe `EXL3_HOST_CACHE_GB` L2 host-RAM `fp16` cache for pure STQ runs (`_cgroup_limit_bytes()`, `48 GB` headroom).

---

## 3. Verified Real Hardware Benchmarks (`NVIDIA RTX PRO 6000 Blackwell`, `96 GB`, `\$2.69/h`)

### 3.1 Single-Layer 384-Expert MoE Microbenchmark (`5120 <-> 2304`, `2048` tokens, `top-6`)
- **Old `1.75-bpw` STQ on `H200` (`\$3.59/h`):** `22.4s / layer` (`20.8s` decode + `1.6s` fwd/bwd)
- **New Official `DeepSeek-V4.1-Flash-1017` `MXFP4` (`7.22 GB/layer`) on `RTX PRO 6000` (`\$2.69/h`):**
  - Forward: **`0.018s`**
  - Backward (`mx.vjp`): **`0.221–0.227s`**
  - Total: **`0.239–0.244s / layer`** — **`~95×` faster MoE!**

### 3.2 End-to-End `loop_sft_train.py` on Official `DeepSeek-V4.1-Flash-1017` `MXFP4` (`KLD = 0.000`)
Tested on `qud19y7lv485ex` (`1× RTX PRO 6000` `96 GB`, `cgroupRAM=175 GB`, `EXL3_QMM_PIN_LAYERS=24-31`, `EXL3_KEEP_ATTN_SIDE=1`):
- **Previous `1.75-bpw` STQ on the exact same `RTX PRO 6000` (`unomonp8d0zmmu`):** Step 1 (`T=2`, `11.9k` tok) = **`725.2s` (`12.1 min`)**, `7%` GPU on step 2.
- **New Official `MXFP4` on `RTX PRO 6000` (`qud19y7lv485ex`):**
  - **Step 1 (cold NVRTC JIT, `T=3`, `4,937` tok):** **`111.4s`** (`ce = 0.6557`, `grad_norm = 0.1217`, `100%` GPU SM, `317 W`)
  - **Step 2 (warm, `T=2`, `7,190` tok):** **`78.0s`** (`ce = 0.5816`, `kl = 0.00033`, `stop = 0.0348`, `grad_norm = 0.3625`, `100%` GPU SM) — **`9.3×` faster than STQ on the same GPU** and **`~2.5–3×` faster than M5 Max** on comparable token lengths!
  - **Step 3 VRAM-headroom catch (pod auto-deleted `GET 404` after 18 min / `\$0.81`):** With `PIN=24-31` (`58 GB`) + `EXL3_KEEP_ATTN_SIDE=1`, `peak_gb` hit `109.15 GB` on `97.9 GB` VRAM and OOMed (`cudaMallocAsync`) when step 3 drew a longer sequence. **Fix:** keep **`EXL3_KEEP_ATTN_SIDE=0`** and pin **`24-28` (`36 GB`)** on `96 GB` GPUs (or **`24-35` (`86.6 GB`) + `EXL3_KEEP_ATTN_SIDE=0`** on `141 GB` H200) so `>= 45–55 GB` VRAM stays free for `24k`-token `T=3` rows!

---

## 4. Recommended Configs & Copy-Paste Commands for the Next Session

### Recommended Env Vars by GPU
| GPU | VRAM / RAM | `EXL3_QMM_PIN_LAYERS` | `EXL3_KEEP_ATTN_SIDE` | Free VRAM Headroom | Expected Warm Speed | 300-step Est. |
|---|---|---|---|---:|---|---|
| **`1× RTX PRO 6000` (`\$2.69/h`)** | `96 GB` / `>=175 GB` | `24-28` (`36 GB` VRAM) | `0` | `~53 GB` | `~55–85s / step` | `~4.5–7h` (`~\$12–19`) |
| **`1× H200` (`\$3.59/h` Comm)** | `141 GB` / `>=200 GB` | `24-35` (all 12 core = `86.6 GB`) | `0` | `~48 GB` | `~35–55s / step` | `~3–4.5h` (`~\$11–16`) |
| **`1× B200/B300` or `2× PRO 6000`** | `180–288 GB` | `all` (all 19 layers = `137 GB`) | `1` (on `>=220 GB`) | `>=43 GB` | `~25–40s / step` | `~2–3.5h` |

### Download Only the 21 Official `DeepSeek-V4.1-Flash-1017` Shards (`139 GiB`, ~80–135s)
```python
import concurrent.futures
from huggingface_hub import hf_hub_download

repo = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
files = ["config.json", "model.safetensors.index.json"] + [
    f"model-{i:05d}-of-00048.safetensors" for i in range(23, 44)
]
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
    list(ex.map(lambda fn: hf_hub_download(repo_id=repo, filename=fn, local_dir="/workspace/dsv41_mxfp4"), files))
```

### Run Unit Tests
```bash
PYTHONPATH=src python -m pytest -v tests/test_qmm_moe.py tests/test_loop.py
```

### Reference Scripts (Ready to Adapt for Full 300-Step `R5-A`)
- `/Volumes/Mover/model-work/loop/r5/run_mxfp4_test.sh` — Working end-to-end official `DeepSeek-V4.1-Flash-1017` `MXFP4` setup + chunk tuning + `loop_sft_train.py` runner.
- `/Volumes/Mover/model-work/loop/r5/launch_mxfp4_test.sh` — Supervisor-compliant RunPod launcher (pushes minimal `~800 KB` `src/tools/bench` tarball, writes `/workspace/JOB.json`, arms self-destruct, confirms `DELETE GET 404`).

---

## 5. Critical Gotchas for the Next Session

1. **Always write `/workspace/JOB.json` on managed RunPod pods:** Local `pod_watchdog.py` deletes any managed pod (`probe-*`, `loop-warm-*`, `eval-*`, `main-*`) without `/workspace/JOB.json` after 10–11 minutes as an orphan.
2. **Never trust `free -g` inside RunPod Docker:** Always check `/sys/fs/cgroup/memory.max` (`175–263 GB` on 1-GPU pods).
3. **Never call `mx.quantize` on a >`2^32`-element tensor on CUDA:** `384 × 2304 × 5120 = 4.53B` overflows CUDA `gridDim` (`cudaGraphAddKernelNode: invalid argument`). Official `MXFP4` loading (`from_mxfp4_index`) reads raw bytes directly so never calls `mx.quantize`, and `from_stq_layer` chunks by `batch_experts=16`.
4. **CLI flag delta (`main` vs `tree-r5`):** `main`'s `tools/loop_sft_train.py` does not yet include the 4 `tree-r5`-only flags (`--guard-eos`, `--kl-stride`, `--long-row-tokens`, `--long-row-max-passes`). Either port those flags to `main` or copy `qmm_moe.py`, `block.py`, `stqtrain.py`, and `prefix/layers.py` into `tree-r5` before launching full 300-step `R5-A`.
5. **Boundary-20 entry provenance:** Existing `r5a_train_entries` (`103 GB`, 458 rows) were produced by the `1.75-bpw` STQ prelude (`layers 0..19`). Official `MXFP4` layers `20..39` train cleanly on them (`ce = 0.58–0.65`, healthy gradients), and for full `KLD = 0` purity you can optionally regenerate boundary-20 entries on the official `MXFP4` prelude (`layers 0..19`).
6. **Account quota note:** RunPod enforces `1` concurrent `(H200, B200, B300)` GPU across the account; `RTX PRO 6000` (`96 GB`, `\$2.69/h` Secure), `H100 NVL`, and `A100` do **not** count against that quota.
