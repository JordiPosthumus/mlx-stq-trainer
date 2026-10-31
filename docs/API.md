# exl3_mlx trainer-core API (for the prefix-cache builder and the orchestrator)

Owner: the trainer-core lead (mlx-stq-trainer). These modules are read-only for the other agents. To change one,
message the owner. Every change is announced, and this file is bumped along with it.

**Stability.**
- **STABLE**: the signature and semantics are frozen. A change needs notice and a version bump here.
- **PROVISIONAL**: being ported in P1.3. It can change until the P1.3 exit test passes against the refs.
- **INTERNAL**: underscore names and quarantine/. Don't import these.

**Process contract.**
- Applies to every process that imports MLX on a shared host.
- **Environment, set before `import mlx`:**
  - `MLX_METAL_GPU_ARCH=applegpu_g16s` on M5. This means non-NAX. fp32 STQ GEMMs must not run on NAX (plan D14).
  - Call `precision.require_tier_a()` at startup.
- **GPU lock:** wrap the job as `tools/with_gpu_lock.sh <job-id> -- cmd...`.
  - That acquires the host gpu-lock under owner `kforge-mlxtrainer-<job>-pid<PID>`.
  - The job runs in its own process group, and the trap releases the lock.
  - Only dead holders that are ours get broken.

API version: 1 (2026-10-31)

## STABLE

### `exl3_mlx.stq`: the trellis format (bit-exact decode, tested against fixtures and full-tensor sha256)
- `quant_from_config(config_path, which) -> StqDecode`
  - `which` is `"expert_quant"` | `"trunk_quant"` | ... (whatever the config block names).
- `decode(packed: mx.array[uint16], dec) -> mx.array`
  - Returns the dense M as `[K, N]` in fp16. It runs as a Metal kernel. Feed the result to `stq_base`.
- `read_stq_linear(path, base, bank=0) -> (trellis np, suh np, svh np)`
  - Use `stq_banks(path, base)` to get the bank count.
- `layer_group_sizes(path, layer, prefix="model.layers", proj="gate_proj") -> list[int]`
- `expert_bank(group_sizes, expert) -> (group, bank)`
  - Maps an expert to its routed bank. This is the spec's map, and it is tested.
- `read_tensor(path, name) -> mx.array`
  - Reads a plain (non-STQ) safetensors tensor.
- `st_header`, `st_read`: raw safetensors access.
- `hadamard128(x)`: orthonormal Hadamard over blocks of 128 on the last axis.

### `exl3_mlx.stq_linear`: the frozen STQ linear (fp32 inside; the input's rounding policy belongs to the caller)
- `stq_base(x, m, suh, svh, *, transpose=False)`
  - Computes `had128(had128(x*suh) @ M) * svh` in fp32. With `transpose=True` it applies the VJP map.
- `stq_linear(x, m, suh, svh)`
  - Same forward as `stq_base`, wrapped in `mx.custom_function`. The VJP is route-B, so dx = the transpose map.
  - The weights are frozen and get no gradient.
- `stq_linear_packed(x, packed, suh, svh, dec)`
  - Decodes on the fly in both forward and backward. Use it to save memory.

### `exl3_mlx.hc`: hyper-connections and norms (spec port, tested against refs rows A/B)
- `rms_norm(x, weight, eps)`
- `sinkhorn(logits, iters=20, eps=1e-6)`
- `hc_pre(streams, pre)`
- `hc_post(value, residual, post, comb)`
- `HyperConnection`
- `final_collapse(h, pre, norm_weight, eps)`

### `exl3_mlx.gate`
- `DeepSeekGate(...)`, with `.scores(x)`, `.select(scores)` and `.combine(scores, indices)`.
- `stable_topk_desc(scores, k)`: a top-k where ties go to the lower index. Plan rule: a flip at score gap 0 counts as a failure.

### `exl3_mlx.precision`
- `require_tier_a() -> dict`
  - Raises if fp32 matmul is not tier-A. That happens under NAX and on wrong-arch hosts.

## PROVISIONAL (P1.3, not yet validated against the refs)

### `exl3_mlx.act_quant`
- `quantize_activation(x, kind)`
  - `kind` is `"fp8"` | `"fp4"` | `"fp4_e8m0"`.
  - Forward is the exact format round trip. Backward is the identity.
- `fake_quant(x, kind)`

### `exl3_mlx.rope`
- `rope(x, config, *, start, compressed, inverse=False)`
  - Uses the f64 table with YaRN, interleaved over the last `qk_rope_head_dim` dims, along axis 0 = position.
- `rope_cos_sin(config, start, length, compressed=...)`

### `exl3_mlx.sparse`
- `core_forward(q, window, compressed, selected, sink, window_size, query_chunk=16)`
  - Shapes are per row, with no batch axis.
- `core_backward(...)`
- `indexer_query_weights`
- `indexer_select(query, weights, keys, candidates, config, layer_id)`
  - Returns `selected` for a consumer layer, sorted ascending with -1 padding.
- `sort_selected(sel)`

### `exl3_mlx.block`: one decoder layer of the trainable suffix (layer-major, low-mem manual backward)
- `LayerWeights(pack_dir, layer, config)` and `Layer(W, config).forward / .backward`.
- The `state` and `store` dict keys are not frozen yet.
- The prefix builder should not depend on `block`. Use `stq_linear` / `hc` / `gate` / `sparse` directly, and ask the
  owner before reusing a segment.

## Not yet available
- `suffix.py`: the exact bf16 head and chunked NLL. Landing in P1.3.
- `train_step(...)`: the P2 entry point the orchestrator will call.
  - Planned signature: `step(rows: list[EntryRef], lora: dict[str, mx.array], opt_state, cfg) -> (loss_stats, grads)`.
  - `grads` covers each LoRA tensor, fp32. Its scale follows plan D19: per-row token-mean NLL, then the mean over rows.
  - Data-parallel combine = the weighted mean over hosts by row count, BEFORE the clip. The clip is applied once
    to the global grad (clip 1.0).
  - Determinism: the P1.6 deliverable. Until it lands, grads differ run to run by about 1e-4 rel.
- Checkpoint layout for the LoRA weights plus Adam state: to be defined in P1.5 / R5, together with the run contract,
  which records the regime (arch, NAX off, dtype policy).

## Orchestrator interface (agreed v0, 2026-10-31; implemented in P2, toy trainer by the orchestration agent)
```python
class Trainer:
    @classmethod
    def from_spec(cls, spec: dict, release: str, *, deterministic: bool = True) -> "Trainer": ...
        # refuses a release / spec-pin / regime (arch, NAX, dtype policy) mismatch
    def row_grads(self, row_ids: list[int]) -> tuple[dict[str, mx.array], list[dict]]: ...
        # fwd+bwd per row; per row: g_r = grad(token-mean NLL_r * sft_weight_r), fp32, NOT divided by R.
        # Returns the CANONICAL-TREE partial sum over row_ids (see below) + per-row stats
        # {row_id, n_tokens, nll_mean, logprob_sum, nonfinite, flips, t_s, peak_gb}.
    def preflight(self, s_max: int, r: int, host: dict) -> int: ...   # R_max per step for this host; caller sub-steps
    def probe(self, probe_set, step: int) -> dict: ...                 # analyze_sweep-compatible JSON
def apply_step(params, grads_sum, R: int, opt_state, cfg) -> tuple[params, opt_state, dict]:
    # g = grads_sum / R; global L2 norm in fp32 over tensors in sorted-name order; clip 1.0;
    # bias-corrected Adam (MLXAdam port, plan D6). Adapter tensors only; runs on the parameter server.
def save_checkpoint(path, params, opt_state, step, data_pos, rng, meta) / load_checkpoint(path) -> ...
    # meta: release sha, SPEC_PIN sha, numerics regime (arch, NAX off, dtype policy, mlx version), tree version.
    # Same-host resume is bit-identical; resume refuses a regime change (R5).
```
**Canonical reduction tree.**
- The rows of a step have positions 0..R-1, in sample_indices order. The tree is a fixed pairwise (left-to-right) tree
  over these positions.
- A host must be given an ALIGNED subtree: a contiguous span [k·2^j, (k+1)·2^j) clipped to R. It returns that
  subtree's sum, tagged with (lo, hi).
- The parameter server combines the subtrees in the same tree.
- Single-host runs use the same function. So data-parallel == single-host bit-for-bit, once the per-row grads are
  deterministic (P1.6).
