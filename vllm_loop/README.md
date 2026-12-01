# `dsv41-loop`: Native `vLLM` Plugin for Looped `DeepSeek-V4.1-Flash-1017`

Out-of-tree `vLLM` general plugin (`vllm.general_plugins`) enabling arbitrary recurrent depth (`T = 1..8+`) and `LoopCD-Hidden` contrast decoding on full-precision `deepseek-ai/DeepSeek-V4.1-Flash-1017` (`MXFP4/FP8`) across:
- **Hopper (`SM90`):** `4×` or `8×` `H200` (`141 GB`) / `H100 NVL` (`94 GB`) via `FlashMLA`
- **Blackwell Server (`SM100` / `SM120`):** `B200` (`180 GB`) / `RTX PRO 6000 Blackwell` (`96 GB`) via `FlashInfer SM120`
- **Merged NVIDIA DGX Sparks (`SM121` `aarch64` GB10):** `4×` or `8× 128 GB` unified LPDDR5x nodes over `200 GbE` QSFP + Ray

For turnkey 1-command Apple Silicon (`M3 Ultra 512 GB` `sushi`) and multi-Spark `vLLM` evaluation, see [`tools/friend_eval/README.md`](../tools/friend_eval/README.md).

---

## Install & Serve

```bash
pip install --no-deps -e ./vllm_loop

# Single-node (e.g. 4x H200 / 4x RTX PRO 6000 96GB):
DSV41_LOOP_DIR=/path/to/r5a-000300 \
DSV41_LOOP_DEPTH=2 \
DSV41_LOOP_CD_OMEGA=0.0 \
vllm serve deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  --tensor-parallel-size 4 \
  --language-model-only \
  --tokenizer-mode deepseek_v41 \
  --reasoning-parser deepseek_v41 \
  --kv-cache-dtype fp8_ds_mla \
  --engram-config '{"cpu_offload":true}' \
  --max-model-len 36864 \
  --enforce-eager \
  --no-swa-bounded-replay \
  --trust-remote-code
```

### Multi-Node Ray / `4× 128 GB` DGX Spark Notes
1. **Ray Environment Variable Propagation:** Always pass `VLLM_RAY_EXTRA_ENV_VAR_PREFIXES_TO_COPY="DSV41_LOOP_,CUDA_,NCCL_,GLOO_,TP_,PYTORCH_,TORCH_,FLASHINFER_"` so remote Ray workers receive `DSV41_LOOP_*` and bind adapters on every TP rank (verify `[dsv41_loop: bound weights on tp_rank=...]` appears `TP` times in logs).
2. **`4× 128 GB` Unified-Memory Engram Offload:** `DeepSeek-V4.1` has two Engram layers (`1` & `14`) totaling `47.2 GiB/rank` at `TP=4` when `cpu_offload=true`. On `128 GB` unified-memory DGX Sparks at `TP=4`, pass `--engram-config '{"disk_offload":true}' --language-model-only --gpu-memory-utilization 0.80` (automatic in [`tools/friend_eval/run_friend_eval`](../tools/friend_eval/run_friend_eval) and [`scripts/run_vllm_fullres_eval.sh`](scripts/run_vllm_fullres_eval.sh)).
