# Loop Training Peak-VRAM & `vLLM` CUDA-Graph Optimizations (Adversarially Audited)

Cross-repo implementation guide for porting the `v4.1` memory and `vLLM` throughput optimizations from `mlx-stq-trainer` (`DeepSeek-V4.1` recurrent depth) into PyTorch looped-transformer repositories (such as `loopedqwen` `train_loop.py`, `train_v3_rlvr.py`, and its `vLLM 0.34.0` loop plugin).

---

## 1. Detached Chunked-Head + Pre-Backward Reference Eviction (`15%–25%` Peak VRAM Reduction at `T=3`)

### Why `T=3` OOMs on Dual Progressive Margin + Teacher KL
When training with **Dual Progressive Margin** ($L_T \le \text{sg}(L_{d=1}) - m_1$ and $L_T \le \text{sg}(L_{T-1}) - m_2$) plus teacher KL ($D_{\text{KL}}(p_{d=1} \,\|\, p_T)$), calling standard PyTorch `loss.backward()` on the combined scalar objective keeps **four heavy buffer sets** alive simultaneously at the exact instant backward enters the coda layers:
1. Pass-1 (`d=1`) coda hidden states (`h_coda_d1`)
2. Pass-$(T-1)$ coda hidden states (`h_coda_prev`)
3. Pass-$T$ final coda hidden states (`h_final`) and all $T$ passes of saved core activations
4. Full-sequence vocabulary logits/log-probs (`[B, S, V]`)

On long reasoning chains (`4k–28k` tokens at `T=3`), that transient peak triggers `cudaMallocAsync` / `CUDA out of memory` right at the start of `coda` backward even when steady-state forward memory has plenty of headroom (see reference implementation in `src/exl3_mlx/loop.py`, `rows_grads_fn` + `head_ce_kl`).

### Critical Invariants Verified by Adversarial Review
1. **Explicit Causal Shift (`[:-1]` vs `[1:]`):** Always slice `h_coda = hidden_states[:, :-1]` and `targets = labels[:, 1:]` up front. Passing unshifted HuggingFace `labels` (`labels[:, t] == input_ids[:, t]`) leaks self-prediction (`loss -> 0`).
2. **Sequence-Mean vs. Filtered Per-Token Progressive Margin:**
   - **Sequence-Mean Margin (`loopedqwen` spec: $\bar{L}_T \le \text{sg}(\bar{L}_{\text{ref}}) - m$):** Compute exact $\bar{L}_T$ in a cheap `torch.no_grad()` chunked NLL pass (or two-stage accumulation when `lm_head` is frozen) so the hinge `1.0 if L_bar_T > L_bar_ref - m else 0.0` evaluates on the **sequence mean**, NOT unfiltered per-token NLL!
   - **Why unfiltered per-token `relu(nll_T - nll_ref + m)` is a bug:** Because $\text{nll}_T \ge 0$ everywhere, on any confident/boilerplate token with $\text{nll}_{\text{ref}}[t] < m$ (typically `70%–85%` of tokens), $\text{nll}_T[t] - \text{nll}_{\text{ref}}[t] + m \ge m - \text{nll}_{\text{ref}}[t] > 0$ **never turns off**, permanently multiplying CE gradients on easy syntax tokens by `1 + 2 * prog_weight` and causing entropy collapse! If you use a per-token margin (as in `src/exl3_mlx/loop.py:554-598`), you **must** mask out confident reference tokens via `nll_ref > max(0.10, m + 0.05)` (and mask `nll_d1` on CoT-elided spans where Pass 0 saw un-elided input).
3. **CUDA `gather` Index Dtype & Tail-KL Clamp:**
   - Store `tk_idx` as `torch.int32` to save 50% RAM, **but always cast `.long()` per chunk** right before `logits.gather(-1, idx_c)`: CUDA's `gather_out_cuda` throws `RuntimeError: Expected dtype int64 for index` on `int32`!
   - Clamp tail probability mass `(1.0 - p_top.sum(-1)).clamp_min(1e-7)` (matching `loop.py:580-581`) because `bfloat16` upward rounding on peaked tokens can make `p_top.sum(-1) > 1.0` and `log(p_tail) -> NaN`.
4. **Per-Chunk Leaf (`h_chunk`) Instead of `h_det[:, s0:s1]`, Plus `model.no_sync()` for DDP/FSDP:**
   - Slicing a single `[B, S, D]` leaf `h_det[:, s0:s1]` creates `<SliceBackward0>`, which allocates a full `[B, S, D]` zero tensor on **every** chunk `.backward()` ($O(S^2/\text{chunk\_size})$ memory traffic!). Instead, pre-allocate `grad_h_final = torch.zeros_like(h_final)` once and detach each chunk (`h_chunk = h_final[:, s0:s1].detach().requires_grad_(True)`), skipping pure-prompt chunks (`if not (tgt >= 0).any(): continue`).
   - Under `DDP` / `FSDP`, if `lm_head` or `final_norm` has `requires_grad=True`, wrap the chunk `.backward()` loop in `with model.no_sync():` so parameter-bucket all-reduces do not fire prematurely on chunk 0!

### Drop-In PyTorch Recipe (`train_loop.py` & `train_v3_rlvr.py`)

```python
import contextlib
import torch

@torch.no_grad()
def chunked_seq_nll_and_topk(
    h_coda_shifted: torch.Tensor,  # [B, S, D] = h_coda[:, :-1] (pre-final_norm)
    targets: torch.Tensor,         # [B, S] int64 = labels[:, 1:] (-100 where masked)
    lm_head: torch.nn.Module,
    final_norm: torch.nn.Module,
    chunk_size: int = 512,
    topk: int = 0,                 # e.g. 64 for top-k teacher KL, 0 if NLL-only
    return_token_nll: bool = False,
):
    B, S, _ = h_coda_shifted.shape
    dev = h_coda_shifted.device
    valid = targets >= 0
    per_seq_cnt = valid.sum(dim=-1).clamp_min(1).float()       # [B]
    per_seq_sum = torch.zeros(B, dtype=torch.float32, device=dev)

    token_nll = torch.zeros((B, S), dtype=torch.float32, device=dev) if return_token_nll else None
    tk_vals = torch.empty((B, S, topk), dtype=torch.bfloat16, device=dev) if topk > 0 else None
    tk_idx = torch.empty((B, S, topk), dtype=torch.int32, device=dev) if topk > 0 else None

    for s0 in range(0, S, chunk_size):
        s1 = min(S, s0 + chunk_size)
        tgt = targets[:, s0:s1]
        vm = tgt >= 0
        if not vm.any():
            if topk > 0:
                tk_vals[:, s0:s1].zero_()
                tk_idx[:, s0:s1].zero_()
            continue
        logits = lm_head(final_norm(h_coda_shifted[:, s0:s1])).float()  # [B, c, V]
        lse = torch.logsumexp(logits, dim=-1)                           # [B, c]
        t_logit = logits.gather(-1, tgt.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        nll = (lse - t_logit).masked_fill(~vm, 0.0)
        per_seq_sum += nll.sum(dim=-1)
        if token_nll is not None:
            token_nll[:, s0:s1] = nll
        if topk > 0:
            vals, idx = torch.topk(logits, k=topk, dim=-1)
            tk_vals[:, s0:s1] = (vals - lse.unsqueeze(-1)).to(torch.bfloat16)
            tk_idx[:, s0:s1] = idx.to(torch.int32)
        del logits, lse, t_logit, nll

    seq_mean_nll = per_seq_sum / per_seq_cnt  # [B] exact per-sequence mean NLL
    return seq_mean_nll, token_nll, tk_vals, tk_idx
```

1. **Right after Pass `0` (`d=1`):** Compute `L_d1, _, tk_vals_d1, tk_idx_d1 = chunked_seq_nll_and_topk(h_coda_d1[:, :-1], labels[:, 1:], lm_head, final_norm, topk=kl_topk)` inside `torch.no_grad()` (passing `kl_mask` if teacher KL is also evaluated on retention rows where `labels == -100`), then **`del h_coda_d1` immediately** before running Pass `1`.
2. **Only when `T >= 3`, right after Pass `T-2` (`Pass 1` at `T=3`):** Compute `L_prev, _, _, _ = chunked_seq_nll_and_topk(h_coda_prev[:, :-1], labels[:, 1:], lm_head, final_norm, topk=0)`, then **`del h_coda_prev` immediately** before running Pass `T-1`. *(When `T == 2`, set `L_prev = None` so `d=1` is not double-penalized!)*
3. **At Pass `T` (`h_final`, shape `[B, S+1, D]`, with frozen `lm_head` & `final_norm`):**
   ```python
   targets = labels[:, 1:]                       # [B, S]
   h_fin_s = h_final[:, :-1]                     # [B, S, D]
   B, S, D = h_fin_s.shape
   valid_mask = (targets >= 0).float()
   kl_mask_f = valid_mask if kl_mask is None else kl_mask[:, 1:].float()
   seq_denom = valid_mask.sum(dim=-1).clamp_min(1.0)     # [B]
   kl_denom = kl_mask_f.sum(dim=-1).clamp_min(1.0)       # [B]
   n_ce = (valid_mask.sum(dim=-1) > 0).sum().clamp_min(1).float()

   # Exact Pass-T sequence-mean NLL in no_grad to evaluate exact sequence-level Dual Progressive Margin hinges
   L_T, _, _, _ = chunked_seq_nll_and_topk(h_fin_s.detach(), targets, lm_head, final_norm, topk=0)
   hinge_d1 = (L_T - L_d1 + margin_d1 > 0.0).float()
   hinge_prev = (L_T - L_prev + margin_prev > 0.0).float() if (T >= 3 and L_prev is not None) else 0.0
   ce_mult = ((valid_mask.sum(dim=-1) > 0).float() * (1.0 + prog_w_d1 * hinge_d1 + prog_w_prev * hinge_prev)) / (n_ce * seq_denom)

   grad_h_final = torch.zeros_like(h_final)      # [B, S+1, D] (last position grad stays 0)
   sync_ctx = model.no_sync() if hasattr(model, "no_sync") else contextlib.nullcontext()
   with sync_ctx:
       for s0 in range(0, S, chunk_size):
           s1 = min(S, s0 + chunk_size)
           tgt = targets[:, s0:s1]
           km = kl_mask_f[:, s0:s1]
           has_ce = bool((tgt >= 0).any())
           has_kl = bool(tk_vals_d1 is not None and kl_weight > 0.0 and (km > 0).any())
           if not (has_ce or has_kl):
               continue                          # skip pure-prompt chunks completely!
           vm = valid_mask[:, s0:s1]
           h_chunk = h_fin_s[:, s0:s1].detach().requires_grad_(True)
           logits = lm_head(final_norm(h_chunk)).float()
           lse = torch.logsumexp(logits, dim=-1)
           t_logit = logits.gather(-1, tgt.clamp_min(0).unsqueeze(-1)).squeeze(-1)
           nll_T = (lse - t_logit) * vm          # [B, c]

           chunk_loss = (nll_T.sum(dim=-1) * ce_mult).sum()
           if has_kl:
               idx_c = tk_idx_d1[:, s0:s1].long()  # MUST cast int32 -> int64 on CUDA!
               rlp = tk_vals_d1[:, s0:s1].float()
               s_top = logits.gather(-1, idx_c) - lse.unsqueeze(-1)
               p_top = rlp.exp()
               p_tail = (1.0 - p_top.sum(-1)).clamp_min(1e-7)
               q_tail = (1.0 - s_top.exp().sum(-1).clamp_max(1.0 - 1e-7)).clamp_min(1e-7)
               # Clamp the TOTAL (K+1)-bucket KL sum (not the tail summand alone, which can be < 0 when q_tail > p_tail!)
               kl_tok = (p_top.mul(rlp - s_top).sum(-1) + p_tail * (p_tail.log() - q_tail.log())).clamp_min(0.0)
               chunk_loss = chunk_loss + kl_weight * ((kl_tok * km).sum(dim=-1) / (B * kl_denom)).sum()

           chunk_loss.backward()
           grad_h_final[:, s0:s1].copy_(h_chunk.grad)
           del h_chunk, logits, lse, t_logit, nll_T, chunk_loss

   del tk_vals_d1, tk_idx_d1, L_d1, L_prev, L_T
   torch.cuda.empty_cache()                      # free head scratch BEFORE coda/core backward!

   # Backprop through coda + T core passes (outside no_sync so DDP/FSDP reduces all trainable trunk params cleanly once!)
   h_final.backward(grad_h_final)
   del h_final, grad_h_final
   ```
   *(Important DDP note: keep `lm_head` & `final_norm` frozen (`requires_grad_(False)`) when wrapping the full model in `DDP`, or wrap only the trainable loop module in `DDP` — otherwise `h_final.backward(...)` outside `no_sync()` arms DDP reducer buckets for `lm_head`/`final_norm` without traversing them!)*

---

## 2. Unlocking Full Decode CUDA Graphs in `vLLM` (`10×–34×` Faster Eval & RLVR Generation)

### Why `--enforce-eager` Kills Looped Serving Speed
Passing `--enforce-eager` to `vLLM` disables CUDA Graph capture for single-token / small-batch decode, collapsing throughput by **`13×–34×`** (e.g., `196 -> 5.7 tok/s` at `c=1` on H100).

### Exact Requirements to Capture Full Decode CUDA Graphs (`vLLM >= 0.34.0`)
You do **not** need TorchDynamo (`mode=3`) to get full CUDA-Graph decode speed in `vLLM` V1 (`0.11+` / `0.34.x`). Instead:

1. **Bind all patched model methods statically once inside `model.__init__`, with zero CPU syncs in `forward`:**
   - Ensure loop entry / LoopCD / LoRA ops never call `.item()`, `torch.count_nonzero(...)`, or host-to-device copies inside `forward` (precompute Python booleans like `ew.is_zero` at load time, and bind all adapter weights in `load_weights` before warmup/capture).
2. **Isolate Per-Pass State Modules Properly by Architecture:**
   - **Pure GQA Qwen (`Qwen2.5` / `Qwen3`):** Instantiate real `vllm.attention.Attention(..., prefix=f"{orig_prefix}.loop_pass_{p}")` submodules inside an `nn.ModuleList` in `__init__` for `p = 1 .. T-1` (do **not** insert raw tensors manually into `static_forward_context`). Each submodule auto-registers in `static_forward_context`, gets its own KV block slice via `bind_kv_cache`, and receives its own `attn_metadata` entry before `graph.replay()`.
     - *FP8 KV-scale note:* If `--kv-cache-dtype fp8` is used with calibrated scales, copy `_k_scale` / `_v_scale` from Pass 0's `self.attn` onto each `loop_pass_{p}` submodule inside `load_weights` before `process_weights_after_loading()`.
     - *KV-VRAM sizing note:* Full-attention GQA Qwen allocates full `max_model_len` KV blocks for every `(L, p)` pass (`1 + (T - 1) * L_core / L_total`, e.g. `~1.9×` KV memory at `T=3`), unlike `DeepSeek-V4.1` where core layers only allocate tiny 128-token SWA caches. Size `--max-num-seqs` / `--gpu-memory-utilization` accordingly.
   - **Hybrid Gated-DeltaNet + Attention Qwen (`Qwen3-Next` / `Qwen3.8-Flash-Next`):** Isolating only the 4 `Attention` layers is **NOT sufficient**! Every looped `GatedDeltaNet` layer mutates its `MambaSpec` `(conv_state, ssm_state)` **in-place** on each pass. You **must** also register per-pass `MambaSpec` state caches (`f"{gdn_prefix}.loop_pass_{p}"`) for every looped `GatedDeltaNet` layer so Pass `p >= 1` reads token $t-1$'s Pass-$p$ recurrent state rather than clobbering Pass `0`'s causal `conv1d` ring buffer and $e^g$ decay state `T` times per token!
3. **Launch `vLLM` with `mode=0` + `FULL_DECODE_ONLY` CUDA Graphs (and fail fast if TorchDynamo `mode != 0` is left on):**
   ```bash
   vllm serve <model> \
     --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}'
   ```
   - `"mode": 0` (`CompilationMode.NONE`) skips TorchDynamo bytecode tracing and `PIECEWISE` graph-break callbacks (which otherwise break on mid-forward Python pass-index swaps), while `GPUModelRunner` still wraps the model in `CUDAGraphWrapper(runtime_mode=CUDAGraphMode.FULL)` — baking each pass's distinct KV/GDN buffer pointers and LoRA GEMMs sequentially into one native decode CUDA graph!
   - Add an explicit init guard (see `vllm_loop/dsv41_loop/plugin.py:730-748`) asserting either `enforce_eager=True` or `(compilation_config.mode == 0 and cudagraph_mode in {"NONE", "FULL_DECODE_ONLY", "FULL"})` so omitting `--compilation-config` fails fast in `<1s` instead of crashing inside TorchDynamo after weight loading.

### 2.4 Fused BF16 Tensor-Core `addmm` LoRA Hooks (`4×` Fewer Kernels, `2.6×–2.9×` Faster Hook Execution)

#### Why Naive Unmerged LoRA Hooks Still Slow Down Captured CUDA Graphs
Even inside a captured `FULL_DECODE_ONLY` CUDA Graph, evaluating 8 unmerged LoRA adapters per layer (`wq_a`, `wkv`, `wq_b`, `wo_a`, `wo_b`, `w1`, `w3`, `w2`) via `.clone()` + `.to(float32)` + FP32 SIMT `matmul` + `* scale` + `.to(bfloat16)` + slice assignment launches **`52` extra GPU kernels per adapted layer** (`1,352`–`1,456` extra kernels/token across `26`–`28` adapted layer-passes at `T=3`). On `4× H200` (`FULL_DECODE_ONLY`), this unmerged FP32 hook overhead measurably cost **`-7.9%` end-to-end decode throughput even at `T=1`** (`997.4 -> 918.7 tok/s` batch, `132.4 -> 121.6 tok/s` at `batch=1`) with zero extra layer passes.

#### Three Bind-Time + Tensor-Core Optimizations (`vllm_loop/dsv41_loop/{math_ops,plugin}.py`)
1. **Pre-Folded `scale` in `FP32` + Native `BF16` Tensor Cores (`DSV41_LOOP_FP32_LORA=1` Debug Fallback):**
   - Multiply `B * (alpha / r)` in `FP32` once at weight-bind time before casting `(A, B_scaled)` to `torch.bfloat16`.
   - `cuBLASLt` `BF16` Tensor-Core `mm` / `addmm` accumulates dot products internally in `FP32`, achieving **`98.9%` bitwise `BF16` parity** (max deviation `1` `BF16` ULP) against full `FP32` LoRA math on real `v41-000060` weights while eliminating `16` `.to(float32)` / `.to(bfloat16)` cast kernels and `8` `* scale` kernels per layer.
2. **Dual-Projection Rank Concatenation (`fused_wqa_wkv` & `fused_w13`):**
   - Whenever two LoRA adapters share the same input activation and write to adjacent slices of a fused base projection (`(wq_a, wkv)` on `_fused_wqa_wkv_gemm` and `(w1, w3)` on `shared_experts.gate_up_proj`), concatenate `A_cat = [A_1 | A_2]` (`[D, r_1 + r_2]`) and construct block-diagonal `B_blk = diag(scale * B_1, scale * B_2)` (`[r_1 + r_2, out_1 + out_2]`) once at bind time (`[5120, 32] @ [32, 1792]` for `(wq_a, wkv)` and `[5120, 32] @ [32, 2 * inter_local]` for `(w1, w3)`).
   - Eliminates both full-buffer `.clone()` copies (`qr_kv.clone()`, `gate_up.clone()`), all 4 slice views/writes, and halves the GEMM count on both sites.
3. **Out-of-Place `torch.addmm(base, x @ A, B_scaled)` (`beta=1.0`):**
   - Fuses `base + mid @ B_scaled` into the second Tensor-Core GEMM epilogue (`0` `.clone()` copies, `0` residual `+` kernels on non-TP-reduced projections), cutting kernel launches **`~4×` (`52 -> 13`–`14` compute kernels per adapted layer; `1,352 -> 338`–`364` kernels/token on `v4.1` `26` layer-passes at `T=3`)**.
   - Across `26` adapted layer-passes on GPU (`MPS` microbenchmark), LoRA hook execution time dropped **`2.86×` at `B=1` (`38.62 -> 13.51 ms/step`)** and **`2.60×` at `B=36` (`53.50 -> 20.61 ms/step`)**.

```python
def fuse_lora_pair_at_bind(
    a1: torch.Tensor, b1: torch.Tensor,
    a2: torch.Tensor, b2: torch.Tensor,
    scale: float, device: torch.device, dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pre-concatenate A=[A1|A2] and block-diagonalize B=diag(s*B1, s*B2) in FP32 once at load."""
    r1, out1 = b1.shape
    r2, out2 = b2.shape
    a_cat = torch.cat((a1.float(), a2.float()), dim=1)
    b_blk = torch.zeros((r1 + r2, out1 + out2), dtype=torch.float32)
    b_blk[:r1, :out1] = b1.float() * scale
    b_blk[r1:, out1:] = b2.float() * scale
    return a_cat.to(device=device, dtype=dtype).contiguous(), b_blk.to(device=device, dtype=dtype).contiguous()

def lora_addmm(base: torch.Tensor, x: torch.Tensor, a: torch.Tensor, b_scaled: torch.Tensor) -> torch.Tensor:
    """2-kernel BF16 Tensor-Core `base + (x @ a) @ b_scaled` (zero .clone(), casts, or scale mul)."""
    out_dim = b_scaled.shape[1]
    if base.shape[-1] != out_dim or base.shape[:-1] != x.shape[:-1]:
        raise ValueError(f"lora_addmm shape mismatch: base={tuple(base.shape)}, x={tuple(x.shape)}, out_dim={out_dim}")
    if base.numel() == 0 or a.shape[1] == 0:
        return base
    x_in = x if x.dtype == a.dtype else x.to(a.dtype)
    x_2d = x_in.reshape(-1, a.shape[0])
    if not (x_2d.is_contiguous() or (x_2d.stride(-1) == 1 and (x_2d.shape[0] <= 1 or x_2d.stride(0) >= x_2d.shape[1]))):
        x_2d = x_2d.contiguous()
    mid = torch.mm(x_2d, a)
    if base.device.type != "cpu" and base.dtype == a.dtype and base.is_contiguous():
        return torch.addmm(base.view(-1, out_dim), mid, b_scaled).view(base.shape)
    delta = torch.mm(mid, b_scaled).view(base.shape)
    return base + delta if delta.dtype == base.dtype else (base.float() + delta.float()).to(base.dtype)
```

---

## 3. Hardware Unified Memory (`cudaMallocManaged`) Paging for Large Frozen MoEs Near VRAM Cap

When looping large MoE models on `80–96 GB` GPUs where frozen base expert weights + `T=3` activations approach HBM capacity:
- **In `MLX-CUDA` (`mlx-stq-trainer/src/exl3_mlx/qmm_moe.py`):** Setting `EXL3_QMM_PIN_LAYERS="all"` (`pin_gpu=True`) stores frozen quantized `mx.array` expert banks in MLX's **`cudaMallocManaged` Unified Memory** pool rather than pageable CPU `numpy` arrays (`pin_gpu=False`), accelerating `T=3` steps by **`3×–9×`** (`28s–80s/step` vs `236s–289s/step`) while letting Blackwell hardware page cold expert blocks cleanly whenever `cudaMallocAsync` needs scratch space (verified past `24k`-token `T=3` steps once transient head/reference tensors are freed before backward).
- **In `PyTorch`:** Standard `.to("cuda")` uses `CUDACachingAllocator` (`cudaMalloc` / `cudaMallocAsync`), which **cannot** oversubscribe HBM via Unified Memory paging. To get hardware UVM paging for frozen MoE expert banks in PyTorch without ZeRO-Offload CPU stalls, allocate only the frozen expert tensors inside a `torch.cuda.MemPool` backed by `torch.cuda.memory.CUDAPluggableAllocator` (`cudaMallocManaged` + `cudaMemAdvise(..., cudaMemAdviseSetReadMostly, device)`), and ensure container `cgroup` host RAM (`/sys/fs/cgroup/memory.max`) has headroom for evicted pages.
