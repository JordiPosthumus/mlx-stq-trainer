# DeepSeek-V4.1 Looped Reasoning (`R5-A`) — 1-Command Eval Kit

Self-contained evaluation kit for **Apple Silicon M3 Ultra (`512 GB`, macOS 26.2+)** (`1.75-bpw` STQ via `sushi`) and **Merged NVIDIA DGX Sparks (`4×` or `8× 128 GB` GB10)** (Full-Precision `MXFP4/FP8` via `vLLM` + `dsv41_loop`).

Zero API keys or private accounts required — base models download automatically from public Hugging Face repos on first run.

---

## 1. Download & Unpack (Mac or DGX Spark)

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
