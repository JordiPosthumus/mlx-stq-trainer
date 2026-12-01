# DeepSeek-V4.1 Looped Reasoning (`R5-A`) — 1-Command Installer & Eval Kit

Drop-in recurrent depth (`33M` params, `132 MB`, `0.006%` of `552B`) for **`deepseek-ai/DeepSeek-V4.1-Flash-1017`** across two engines:
- **Apple Silicon Macs (`48 GB`, `64 GB+`, `128 GB`, `256–512 GB`)** — powered by **[`sushi`](https://github.com/beamivalice/sushi)** (`STQ-1.75bpw` & `STQ-2.7bpw` packs by `beamster`, streaming routed experts from NVMe SSD into unified Metal RAM; see [`beamivalice/sushi#280`](https://github.com/beamivalice/sushi/pull/280)).
- **NVIDIA CUDA (`4× 96 GB RTX PRO 6000`, `4× H200`, or Merged `DGX Sparks`)** — powered by **[`vLLM`](https://github.com/vllm-project/vllm)** (`MXFP4` MoE + `FP8` MLA KV cache) via our zero-fork `dsv41_loop` plugin.

---

## 0. One-Command Apple Silicon Mac Installer (`64 GB+` Recommended, `48 GB` Adventurous)

```bash
curl -fsSL https://raw.githubusercontent.com/jasontitus/dsv41-loop-eval/main/install_mac.sh | bash
```

- **Zero Re-Downloading:** Automatically detects and reuses any existing `~/.sushi/models/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw` (or `STQ-2.7bpw`, or custom `STQ_PACK_DIR=/path`) with **`0 GB` re-downloaded**.
- **Auto-Tuned Expert Cache (`--ssd-budget-gb`):** Sets `16 GB` on `48 GB` Macs (close heavy apps first), `30 GB` on `64 GB`, `50 GB` on `96 GB`, `68 GB` on `128 GB`, `135 GB` on `192–256 GB`, and `180–260 GB` (100% RAM-pinned) on `512 GB` `M3 Ultra`.
- Starts an OpenAI-compatible server on `http://127.0.0.1:11434/v1` (`R5-A@300`, `loop=2 + LoopCD ω=0.3`) ready for **Claude Code**, **Cursor**, **Cline**, or Open WebUI (`NO_SERVE=1` to install without launching; `QUANT=2.7bpw` to select the `2.7-bpw` STQ pack).

---

## 1. Download & Unpack Full Benchmark Kit (Mac or CUDA / DGX Spark)

```bash
curl -fL https://github.com/jasontitus/dsv41-loop-eval/releases/latest/download/dsv41-loop-friend-eval-kit.tar.gz | tar xz
cd dsv41-loop-friend-eval-kit
```

---

## 2. Quickstart A — Mac Studio **`M3 Ultra 512 GB`** (`1.75-bpw` STQ, 100% RAM-Pinned)

```bash
# Optional ~15-minute sanity check (4 fast baseline-failing problems):
./run_friend_eval 2 --cd off --suite fast4

# Run Loops 2 & 3 (with AND without LoopCD omega=0.3) across all 33 LCBv6 problems:
./run_friend_eval 2-3

# Run Loops 4, 5 & 6 (with AND without LoopCD omega=0.3):
./run_friend_eval 4-6
```

- **512 GB RAM Auto-Tuning:** Automatically sets `--ssd-budget-gb 180` so **100% of the `125 GB` STQ pack + experts stay pinned in RAM** (zero SSD I/O, safely below macOS Metal's `384 GiB` default wired-memory ceiling) with full uncontended GPU bandwidth (`819 GB/s`).
- **macOS Version Note:** Bundled `sushi` Metal NAX kernels target **macOS 26.2+**.
- **Resumable:** Safe to `Ctrl-C` and re-run anytime — completed problems are never re-generated.

---

## 3. Quickstart B — **Merged NVIDIA DGX Sparks (`4×` or `8× 128 GB` GB10)** (Full-Precision `MXFP4/FP8`)

Full-Precision `deepseek-ai/DeepSeek-V4.1-Flash-1017` runs across **`4` (or `8`) merged `128 GB` DGX Sparks** over `200 GbE` QSFP. *(On `4× 128 GB` unified-memory Sparks, `run_friend_eval` automatically enables `--language-model-only` and NVMe `disk_offload` for the two `47.2 GiB/rank` Engram tables so unified LPDDR5x has plenty of KV-cache & OS headroom!)*

### Case 1: Sparks are *already* joined in a Ray cluster (`ray status` shows >= 4 GPUs)
```bash
./run_sparks_vllm_cluster.sh 2-3
./run_sparks_vllm_cluster.sh 4-6
```

### Case 2: Raw SSH-reachable Sparks (auto-sets up venv + plugin + Ray over 200GbE NIC, downloads model once & syncs over 200GbE)
```bash
./run_sparks_vllm_cluster.sh --sparks 192.168.100.1,192.168.100.2,192.168.100.3,192.168.100.4 -- 2-3
./run_sparks_vllm_cluster.sh --sparks 192.168.100.1,192.168.100.2,192.168.100.3,192.168.100.4 -- 4-6
```
*(Add `--shared-fs` if all Sparks share an NFS home directory.)*

---

## 4. Splitting Across Separate Machines (`--shard k/N`)

```bash
./run_friend_eval 2-3 --shard 1/2   # Machine 1
./run_friend_eval 2-3 --shard 2/2   # Machine 2
```

---

## 5. Output Files to Send Back

After each arm completes, a live Markdown scoreboard (with built-in Stock `1.75-bpw` and Stock Full-Precision baselines) is printed to the terminal and saved to:
- `results/FRIEND_EVAL_SUMMARY.md`
- `results/FRIEND_EVAL_SUMMARY.json`
- `results/*/results.jsonl`

---

## 6. Credits & Upstream Inspiration

- **Trainer Lineage:** The recurrent-depth trainer ([`jasontitus/mlx-stq-trainer`](https://github.com/jasontitus/mlx-stq-trainer)) evolved from **[`UnstableLlama/exl3-qlora`](https://github.com/UnstableLlama/exl3-qlora)**, originally built on **Turboderp's [`ExLlamaV3`](https://github.com/turboderp-org/exllamav3)** trellis quantization codebooks and Hadamard QLoRA math.
- **Apple Silicon Inference & Packs:** Powered by **[`beamivalice/sushi`](https://github.com/beamivalice/sushi)** ([PR `#280`](https://github.com/beamivalice/sushi/pull/280)), **`beamster`**'s `STQ-1.75bpw` and `STQ-2.7bpw` Hugging Face packs, and **LoopCD** ([`arXiv:2610.02185`](https://arxiv.org/abs/2610.02185)).
- **CUDA Full-Precision Inference:** Powered by **[`vLLM`](https://github.com/vllm-project/vllm)** via the drop-in `dsv41_loop` plugin.
