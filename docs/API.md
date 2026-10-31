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
- **GPU lock:** wrap the job as `tools/with_gpu_lock.sh <job-id> [--attempt N] -- cmd...`.
  - Holders use the fleet grammar, `train:mlxtrainer-<job>:<attempt>:<pid>` (kforge fleet/gpulock.py `make_owner`).
  - `<pid>` is the wrapper. It makes itself a process-group leader and runs the job inside that group.
  - Dead-holder rule (shared with fleet `release_if_dead`): a holder is dead iff its pid is gone AND the process group
    that pid leads is empty.
  - The wrapper breaks only dead holders that are ours (`train:mlxtrainer-*`). It kills its own group on
    EXIT/INT/TERM and releases the lock only when it is the recorded holder.
  - Scenario test: `tools/test_with_gpu_lock.sh` (private lock dir).

API version: 1.1 (2026-10-31; orchestrator interface v0.1)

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

## STABLE since 2026-10-31 13:1x (passed the pinned-spec fixtures; see K/P1_3_P1_6_RESULTS_2026-10-31.md §2)

### `exl3_mlx.act_quant`
- `quantize_activation(x, kind)`
  - `kind` is `"fp8"` | `"fp4"` | `"fp4_e8m0"`.
  - Forward is the exact round trip; backward is the identity.
  - Bitwise vs the spec on the CPU stream. On the GPU it is bitwise for normal and zero inputs. Metal flushes
    subnormal inputs to zero, so for 0 < |v| < 2^-126 only the sign of a zero, or a value <= 2^-126, can differ.
- `fake_quant(x, kind)`

### `exl3_mlx.rope`
- `rope(x, config, *, start, compressed, inverse=False)`
  - Position runs along axis 0.
  - `compressed=True` is the compress_rope_theta + YaRN regime, for ratio >= 1 layers. `compressed=False` is
    rope_theta, for ratio-0 layers.
  - Bitwise vs the spec.
- `rope_cos_sin(config, start, length, compressed=...)`

### `exl3_mlx.sparse`
Shapes are per row, with no batch axis.
- `core_forward(q, window, compressed, selected, sink, window_size, query_chunk=16)`: within 1 bf16 ulp of the spec.
- `select_index_scores(scores, visible, *, topk, block_size=8, candidates=None)`: the consumer path, integer-equal to
  the spec.
- `candidate_mask(packed, entries, block_size)`
- `indexer_query_weights(x, qr, iq_b_linear, weights_proj, config, start=0)`
- `indexer_select(query, weights, keys, candidates, config, layer_id, query_chunk=16, return_scores=False)`: the
  consumer path, integer-equal at the real top-512.
- `sort_selected(sel)`
- Trainer-internal (not STABLE): `core_backward`, `_window_local`, `_overlap_add`.
- Not ported, prefix-builder scope: the candidate SOURCE path (layer 20's top-2048 blocks), index-key production, and
  the compressors.

## PROVISIONAL, pinned by file sha: `exl3_mlx.block` no-grad layer forward (consumer layers 21-39)

```python
W = LayerWeights(pack_dir, L, cfg_text, trunk_dec, expert_dec)
outs, ffn_pres, store = Layer(W, scale=0.0).forward([h], [pre], lora_zeros, state)
```

**Arguments and state.**
- `state` is a dict of per-row lists:
  - `shared_kv`: layer 20's kv0, [S,512] bf16;
  - `index_keys`: kv1, [S,128];
  - `candidates`: kv3, [S,P] u8;
  - `selected`: start with [S,0] int32.
- Index-source layers (24/28/32/36) overwrite `selected`, and later layers reuse it, as in the spec.
- `lora_zeros` is a zero (aq, bq, ao, bo) tuple.
- Returns `h_out`, and `ffn_pre` (the next layer's pre).

**Properties.**
- Forward deterministic: there are no colliding scatters, and runs are byte-identical on a real 3000-token entry.
- The kwargs `select` and `taped_idx` are stable.
- The `store` keys and `backward` are trainer-internal.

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

## Orchestrator interface (v0.1, 2026-10-31; implemented in P2; the toy trainer belongs to the orchestration agent)
```python
class Trainer:
    @classmethod
    def from_spec(cls, spec: dict, release: str, *, deterministic: bool = True) -> "Trainer": ...
        # Refuses a mismatch in release, spec-pin or regime (arch, NAX, dtype policy, mlx version), and in the LoRA init
        # file's sha256. The init is a shipped, content-addressed safetensors file, never an RNG draw.
    def row_grads(self, row_ids: list[int], acc=None) -> tuple[dict[str, mx.array], list[dict]]: ...
        # Forward + backward per row. Per row: g_r = sft_weight_r * grad(token-mean NLL_r), fp32, NOT divided by R.
        # SPEC ORDER: a LEFT FOLD over the rows in sample_indices order, acc = acc + g_r (fp32 adds, one per row).
        # `acc` carries the fold across sub-steps (pass the previous return value).
        # Returns (acc, per-row stats {row_id, n_tokens, nll_mean, logprob_sum, nonfinite, route_flips_recompute,
        # t_s, peak_gb}).
    def preflight(self, s_max: int, r: int, host: dict) -> int: ...   # R_max per step for this host; caller sub-steps
    def probe(self, probe_set, step: int) -> dict: ...                 # analyze_sweep-compatible JSON
def apply_step(params, grads_sum, R: int, opt_state, cfg) -> tuple[params, opt_state, dict]:
    # Always on the CPU stream (every mode). The arithmetic is exactly the spec's (dsv41 train_dpo sft_step + optim):
    #   g = grads_sum / R                                  (fp32)
    #   total = sqrt(sum over tensors of float(sum(g*g) in fp32))    (Python float64 across tensors, SORTED adapter-key order)
    #   scale = min(1.0 / (total + 1e-6), 1.0); g = g * scale        (clip 1.0)
    #   MLXAdam(bias_correction=True): m = b1 m + (1-b1) g; v = b2 v + (1-b2) g^2;
    #     c1 = lr / (1 - b1**t), c2 = rsqrt(1 - b2**t), both computed IN FP32 (the spec casts to p.dtype; NOT float64);
    #     p -= (c1 * m) / (sqrt(v) * c2 + eps), with betas (0.9, 0.999), eps 1e-8, no weight decay, fixed lr.
    # Adapter tensors only.
def save_checkpoint(path, params, opt_state, step, data_pos, rng, meta) / load_checkpoint(path) -> ...
    # meta: release sha, SPEC_PIN sha, LoRA-init sha, numerics regime (arch, NAX off, dtype policy, mlx version),
    # token/attempt (attempt-scoped dirs). Same-host resume is bit-identical; resume refuses a regime change (R5).
```
**Reduction order.**
- Single-host: the left fold above, which is the spec's (`accumulated = a + b` in pair order). The fold is carried
  across sub-steps.
- Data parallel is deferred (orchestration review O1). The aligned-subtree pairwise tree returns only with DP, as a
  separate, versioned order.
