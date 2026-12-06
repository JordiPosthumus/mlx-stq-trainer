# Historical Legacy Plugin (`vllm_looped_dsv41`)

> **Deprecated / Historical:** Use [`../vllm_loop/`](../vllm_loop/) (`dsv41_loop`) instead.

`vllm_looped_dsv41/` was the earlier eager-only prototype plugin (`vLLM 0.34.0`, requires `--enforce-eager` and fixed `L36–39` coda layers — it **does not** support Open-Channel `v41-000060`'s `coda_lora_layers: 2`).

For all current DeepSeek-V4.1 serving and evaluation (including `FULL_DECODE_ONLY` CUDA Graphs, fused BF16 Tensor-Core `addmm` LoRA hooks, and `v41-000060`), use **[`vllm_loop/`](../vllm_loop/)** or the turnkey installer in [`jasontitus/dsv41-loop-eval`](https://github.com/jasontitus/dsv41-loop-eval).
