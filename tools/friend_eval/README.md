# DeepSeek-V4.1 Looped Reasoning (`R5-A@300`) — 1-Command Installer & Eval Kit

Drop-in recurrent depth (`35.4M` params, `~135 MiB` FP32 / `~71 MB` BF16, `0.0064%` of `552B`, looping 12 middle layers `L24–35` with coda `L36–39` — weights on Hugging Face at **[`sliderforthewin/Looped-DeepSeek-V4.1-Flash`](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash)**) for **`deepseek-ai/DeepSeek-V4.1-Flash-1017`** across two open-source engines:
- **Apple Silicon Macs (`64 GB+` recommended, or an adventurous `48 GB` Mac — `macOS 26.2+`)** — powered by **[`sushi`](https://github.com/beamivalice/sushi)** (`STQ-1.75bpw` & `STQ-2.7bpw` packs by `beamster`, streaming routed experts + Engram tables from NVMe SSD; see [`beamivalice/sushi#280`](https://github.com/beamivalice/sushi/pull/280)).
- **NVIDIA CUDA (`4× >=94 GB` GPUs like `RTX PRO 6000 96GB` / `H100 NVL` / `H200`, `8× 80 GB H100`, or Merged `DGX Sparks`)** — powered by **[`vLLM`](https://github.com/vllm-project/vllm)** (`>= 0.34.1rc1` nightly, `MXFP4` MoE + `FP8` MLA KV cache) via our zero-fork `dsv41_loop` plugin.

---

## 0A. One-Command Apple Silicon Mac Installer (`macOS 26.2+`, `64 GB+` Recommended / `48 GB` Adventurous)

```bash
curl -fsSL https://raw.githubusercontent.com/jasontitus/dsv41-loop-eval/main/install_mac.sh | bash
```

- **Zero Re-Downloading:** Automatically detects and reuses any existing `STQ-1.75bpw` or `STQ-2.7bpw` pack in `~/.sushi/models/beamster/...`, `~/.sushi/models/...`, `~/.cache/huggingface/hub/...`, or custom `STQ_PACK_DIR=/path` with **`0 GB` re-downloaded**.
- **Disk Footprint & External SSD Support:** If weights aren't cached yet, `STQ-1.75bpw` needs **`~330 GiB` free on NVMe** (`~120 GiB` `1.75-bit` transformer + `189 GiB` NVMe-streamed Engram lookup tables, which use `0 GB` of RAM; `~450 GiB` for `STQ-2.7bpw`). On `512 GB`-SSD laptops, store weights on an external Thunderbolt/USB4 SSD via:
  ```bash
  STQ_PACK_DIR=/Volumes/<YourDrive>/dsv41-stq curl -fsSL https://raw.githubusercontent.com/jasontitus/dsv41-loop-eval/main/install_mac.sh | bash
  ```
- **Smart Live-RAM Auto-Budgeting:** Uses `sushi`'s built-in `LoadPlanner` on `48 / 64 / 96 / 128 / 192 / 256 GB` Macs (automatically stepping down to fit your Mac's Metal GPU limit and currently free RAM, plus `--no-vision` below `96 GB`), and pins `100%` of weights in RAM (`--ssd-budget-gb 180` / `260`) on `512 GB` `M3 Ultra`.
- **Connect Your Clients (`http://127.0.0.1:11434`):**
  - **Built-in Browser Chat UI:** `open http://127.0.0.1:11434`
  - **Claude Code:** `ANTHROPIC_BASE_URL=http://127.0.0.1:11434 ANTHROPIC_API_KEY=sushi claude --model DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw`
  - **OpenAI-Compatible Local Agents (`Cline`, `Roo Code`, `OpenCode`, `Continue`, `curl`):** Base URL `http://127.0.0.1:11434/v1`, Model `DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw` *(note: Cursor routes custom OpenAI URLs through Cursor's cloud servers unless exposed via a tunnel; local CLI/IDE agents connect to `127.0.0.1` directly).*

---

## 0B. One-Command NVIDIA CUDA (`vLLM`) Installer (`4× >=94 GB` or `8× 80 GB` GPUs)

Inside a Python environment with `vLLM >= 0.34.1rc1` (`uv pip install --pre vllm --extra-index-url https://wheels.vllm.ai/nightly`):

```bash
curl -fsSL https://raw.githubusercontent.com/jasontitus/dsv41-loop-eval/main/install_cuda.sh | bash
```

Downloads only the lightweight `250 MB` adapter + `vllm_loop` archive, registers `dsv41_loop` cleanly, reuses any cached `deepseek-ai/DeepSeek-V4.1-Flash-1017` snapshot (`~500 GiB` on disk if downloading fresh), auto-selects Engram `cpu_offload` vs `disk_offload`, and launches `~/.local/bin/dsv41-vllm-serve` (`loop=2`, `ω=0.0`) on `:8000/v1`.

---

## 1. Download & Unpack Full Benchmark Kit (Mac or CUDA / DGX Spark)

```bash
curl -fL https://github.com/jasontitus/dsv41-loop-eval/releases/latest/download/dsv41-loop-friend-eval-kit.tar.gz | tar xz
cd dsv41-loop-friend-eval-kit
```

*(All LiveCodeBench v6 problem split lists — `all33.txt`, `r13.txt`, `lcb20.txt`, `smoke4.txt`, `fast4.txt`, `lcb60.txt` — are also browsable directly in [`bench_data/`](bench_data/) in this repo.)*

---

## 2. Quickstart A — Apple Silicon Mac Benchmark (`M3 Ultra 512 GB` / `M-Series 64 GB+`)

```bash
# Quick 4-problem hard canary:
./run_friend_eval 2 --suite smoke4

# Run Loops 2 & 3 (with AND without LoopCD omega=0.3) across all 33 LCBv6 problems:
./run_friend_eval 2-3

# Test higher-precision 2.7-bpw STQ pack on 128 GB–512 GB Macs:
./run_friend_eval 2 --quant 2.7bpw --suite smoke4
```

---

## 3. Quickstart B — Merged NVIDIA DGX Sparks (`4×` or `8× 128 GB` GB10 over `200 GbE`)

```bash
# Already joined in a Ray cluster (`ray status` shows >= 4 GPUs):
./run_sparks_vllm_cluster.sh 2-3

# Or bootstrap raw SSH-reachable Sparks automatically over 200GbE:
./run_sparks_vllm_cluster.sh --sparks 192.168.100.1,192.168.100.2,192.168.100.3,192.168.100.4 -- 2-3
```

---

## 4. Credits & Upstream Inspiration

- **Trainer Lineage:** [`jasontitus/mlx-stq-trainer`](https://github.com/jasontitus/mlx-stq-trainer) evolved from **[`UnstableLlama/exl3-qlora`](https://github.com/UnstableLlama/exl3-qlora)** (`068f586c`), originally built on **Turboderp's [`ExLlamaV3`](https://github.com/turboderp-org/exllamav3)** trellis quantization codebooks and Hadamard QLoRA math.
- **Apple Silicon Inference & Packs:** Powered by **[`beamivalice/sushi`](https://github.com/beamivalice/sushi)** ([PR `#280`](https://github.com/beamivalice/sushi/pull/280)), **`beamster`**'s `STQ-1.75bpw` and `STQ-2.7bpw` Hugging Face packs, and **LoopCD** ([`arXiv:2610.02185`](https://arxiv.org/abs/2610.02185)).
- **CUDA Full-Precision Inference:** Powered by **[`vLLM`](https://github.com/vllm-project/vllm)** via the drop-in `dsv41_loop` plugin.
