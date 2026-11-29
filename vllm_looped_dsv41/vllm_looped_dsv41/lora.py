"""LoRA sites on vLLM's DeepSeek-V4.1 layer, bound per module instance (no vLLM class is changed).

Trainer semantics (exl3_mlx/block.py): lora_a [in, r], lora_b [r, out], y = base(x) + scale * (x @ a) @ b, the sum in
fp32 rounded once. Here the base output arrives already rounded to bf16 by vLLM's GEMM and the fp32 delta is added
before one more rounding (a double rounding the trainer does not have; well under the FP8 weight noise).

Sites and their tensor-parallel layout in vLLM v0.34 (vllm/models/deepseek_v41/attention.py, deepseek_v4/nvidia/model.py):
  wq_a, wkv   attn.fused_wqa_wkv   MergedColumnParallelLinear(disable_tp): replicated, out = [wq_a 1280 | wkv 512]
  wq_b        attn.wq_b            ColumnParallelLinear: out sharded by rank (heads)
  wo_a        attn.wo_a            DeepseekV4GroupedWoA: n_groups groups, rank r owns groups [r*Gl, (r+1)*Gl)
  wo_b        attn.wo_b            RowParallelLinear: in sharded by rank
  w1, w3      shared.gate_up_proj  MergedColumnParallelLinear: out = [gate_local | up_local]
  w2          shared.down_proj     RowParallelLinear: in sharded by rank
Row-parallel sites: u = x_local @ a[rows of this rank] is all-reduced (n x r, tiny), then delta = u @ b is added on
every rank when the module reduces its own output (reduce_results), else on rank 0 only (the caller's later all-reduce
sums the partials, and adds the delta once).
"""
from __future__ import annotations

import types

import torch

from .ops import fake_fp8_g32, lora_delta, true_fp32


def _tp():
    try:
        from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
    except ImportError:  # CPU unit tests without vLLM
        return 0, 1
    # inside vLLM the TP group must exist: a silent (0, 1) would apply rank 0's shards on every rank
    return get_tensor_model_parallel_rank(), get_tensor_model_parallel_world_size()


def _all_reduce(u):
    _, ws = _tp()
    if ws == 1:
        return u
    from vllm.distributed import tensor_model_parallel_all_reduce
    return tensor_model_parallel_all_reduce(u)


def _dense(x):
    """A bf16/fp32 tensor from x, dequantizing a QuantizedActivation if a fused producer handed us one."""
    if isinstance(x, torch.Tensor):
        return x
    raise TypeError(f"LoRA site got {type(x).__name__}; run with the fused activation quant producers disabled")


_ON = {}


def _on(t, ref):
    """t (fp32, held on CPU) on ref's device, copied once per device and cached (parameters may be on `meta` while
    the model is built, so nothing is placed at bind time)."""
    if t.device == ref.device:
        return t
    key = (id(t), str(ref.device))
    hit = _ON.get(key)
    if hit is None:
        hit = _ON[key] = (t, t.to(device=ref.device, dtype=torch.float32).contiguous())
    return hit[1]


def _on2(pair, ref):
    return _on(pair[0], ref), _on(pair[1], ref)


def _row_parallel_delta(x_local, a, b, scale, reduces):
    """delta for a row-parallel site from this rank's input shard; see the module docstring."""
    rank, ws = _tp()
    k = x_local.shape[-1]
    if a.shape[0] != k * ws:
        raise ValueError(f"row-parallel LoRA: a has {a.shape[0]} rows, local input {k} x tp {ws}")
    with true_fp32():
        u = x_local.float() @ _on(a, x_local)[rank * k:(rank + 1) * k]
    u = _all_reduce(u)
    with true_fp32():
        d = float(scale) * (u @ _on(b, x_local))
    if not reduces and rank != 0:
        return torch.zeros_like(d)
    return d


def _add(base, delta):
    return (base.float() + delta).to(base.dtype)


def _orig_can_fuse(attn):
    """The stock `_can_fuse_query_quant` (a cached_property upstream), evaluated once on first use."""
    if "_loop_orig_can_fuse" not in attn.__dict__:
        for k in type(attn).__mro__:
            d = k.__dict__.get("_can_fuse_query_quant")
            if d is not None and not isinstance(d, property):
                attn.__dict__["_loop_orig_can_fuse"] = bool(d.func(attn) if hasattr(d, "func") else d.__get__(attn))
                break
        else:
            raise AttributeError(f"{type(attn).__name__} has no _can_fuse_query_quant")
    return attn.__dict__["_loop_orig_can_fuse"]


def override_query_fuse(attn, fn):
    """Make attn._can_fuse_query_quant (read as a bool each forward) = fn(stock value), live per call. Composes with an
    earlier override. Done with a per-instance subclass, since a property on the class beats the instance dict."""
    cls = type(attn)
    if not cls.__dict__.get("_loop_dynamic_fuse", False):
        attn.__class__ = type(cls.__name__ + "Looped", (cls,), {
            "_loop_dynamic_fuse": True,
            "_can_fuse_query_quant": property(lambda self: bool(self.__dict__["_loop_fuse_fn"](_orig_can_fuse(self)))),
        })
    prev = attn.__dict__.get("_loop_fuse_fn", lambda orig: orig)
    attn.__dict__["_loop_fuse_fn"] = lambda orig: fn(prev(orig))


def bind_attention(attn, sites: dict, scale: float, active=lambda: True):
    """Bind wq_a / wkv / wq_b / wo_a / wo_b LoRA onto one DeepseekV4Attention instance; each site adds its delta only
    while active() (the core LoRA is live on passes >= 1 only)."""
    rank, ws = _tp()
    keep = lambda t: t.detach().to("cpu", torch.float32).contiguous()  # noqa: E731
    S = {k: (tuple(keep(x) for x in v) if k != "wo_a" else [tuple(keep(x) for x in p) for p in v])
         for k, v in sites.items()}
    attn._loop_lora = S

    if "wq_a" in S or "wkv" in S:
        mod = attn.fused_wqa_wkv
        orig = mod.forward
        nq = attn.q_lora_rank

        def fwd_wqa_wkv(self, x, *args, **kw):
            out, bias = orig(x, *args, **kw)
            if not active():
                return out, bias
            xd = _dense(x)
            parts = []
            if "wq_a" in S:
                parts.append((slice(0, nq), lora_delta(xd, *_on2(S["wq_a"], xd), scale)))
            if "wkv" in S:
                parts.append((slice(nq, out.shape[-1]), lora_delta(xd, *_on2(S["wkv"], xd), scale)))
            out = out.clone()
            for sl, d in parts:
                out[..., sl] = _add(out[..., sl], d)
            return out, bias
        mod.forward = types.MethodType(fwd_wqa_wkv, mod)

    if "wq_b" in S:
        # the fused q-norm + FP8 quant would hand wq_b a QuantizedActivation; the LoRA needs the bf16 normed query
        # (only while the LoRA is active: pass 0 keeps the stock fused path)
        override_query_fuse(attn, lambda orig: False if active() else orig)
        mod = attn.wq_b
        orig_b = mod.forward
        a, b = S["wq_b"]
        n_out = b.shape[1] // ws
        b_local = b[:, rank * n_out:(rank + 1) * n_out].contiguous()

        def fwd_wq_b(self, x, *args, **kw):
            out = orig_b(x, *args, **kw)
            if not active():
                return out
            ret_tuple = isinstance(out, tuple)
            y = out[0] if ret_tuple else out
            xd = _dense(x)
            d = lora_delta(xd, _on(a, xd), _on(b_local, xd), scale)
            if y.shape[-1] != d.shape[-1]:
                raise ValueError(f"wq_b: local out {y.shape[-1]} != LoRA shard {d.shape[-1]}")
            y = _add(y, d)
            return (y,) + tuple(out[1:]) if ret_tuple else y
        mod.forward = types.MethodType(fwd_wq_b, mod)

    if "wo_a" in S and len(S["wo_a"]) != attn.n_groups:
        raise ValueError(f"wo_a LoRA has {len(S['wo_a'])} groups, the layer {attn.n_groups}")
    if "wo_a" in S or "wo_b" in S:
        from vllm.models.deepseek_v41.nvidia.ops import o_proj as OP
        orig_o_proj = attn._o_proj

        def o_proj(self, attn_out, positions):
            if not active():
                return orig_o_proj(attn_out, positions)
            o = attn_out[:, : self.n_local_heads, :]
            cos_sin = self.rotary_emb.cos_sin_cache
            kw = dict(n_groups=self.n_local_groups, heads_per_group=self.n_local_heads // self.n_local_groups,
                      nope_dim=self.nope_head_dim, rope_dim=self.rope_head_dim)
            z = self.wo_a.grouped_forward(o, positions, cos_sin, o_lora_rank=self.o_lora_rank,
                                          einsum_recipe=self._einsum_recipe,
                                          tma_aligned_scales=self._tma_aligned_scales, **kw)
            if "wo_a" in S:
                # the trainer feeds wo_a (base and LoRA) the fp8 e4m3 g32 round trip of the inverse-rotated groups
                xg = fake_fp8_g32(self.wo_a.grouped_input(o, positions, cos_sin, **kw))  # [n, G_local, gdim]
                g0 = rank * self.n_local_groups
                z = z.clone()
                for j in range(self.n_local_groups):
                    ga, gb = S["wo_a"][g0 + j]
                    z[:, j] = _add(z[:, j], lora_delta(xg[:, j], _on(ga, xg), _on(gb, xg), scale))
            zf = z.flatten(1)
            y = self._wo_b_proj(zf)
            if "wo_b" in S:
                if self.gemm_rs is not None:
                    raise RuntimeError("wo_b LoRA with GEMM-RS (sequence parallel) is not supported")
                y = _add(y, _row_parallel_delta(zf, *S["wo_b"], scale, bool(self.wo_b.reduce_results)))
            return y
        attn._o_proj = types.MethodType(o_proj, attn)
        attn._loop_lora_o_proj = OP  # keep the import alive for debugging


def bind_shared_expert(mlp, sites: dict, scale: float, active=lambda: True):
    """Bind w1 / w3 / w2 LoRA onto one DeepseekV4MLP (the shared expert)."""
    rank, ws = _tp()
    keep = lambda t: t.detach().to("cpu", torch.float32).contiguous()  # noqa: E731
    S = {k: tuple(keep(x) for x in v) for k, v in sites.items() if k in ("w1", "w3", "w2")}
    if not S:
        return
    mlp._loop_lora = S
    gu, dn = mlp.gate_up_proj, mlp.down_proj
    orig_gu, orig_dn = gu.forward, dn.forward

    def local_cols(b):
        n = b.shape[1] // ws
        return b[:, rank * n:(rank + 1) * n].contiguous()
    w1 = (S["w1"][0], local_cols(S["w1"][1])) if "w1" in S else None
    w3 = (S["w3"][0], local_cols(S["w3"][1])) if "w3" in S else None

    def fwd_gu(self, x, *args, **kw):
        out, bias = orig_gu(x, *args, **kw)
        if not active():
            return out, bias
        xd = _dense(x)
        half = out.shape[-1] // 2
        out = out.clone()
        if w1 is not None:
            if w1[1].shape[1] != half:
                raise ValueError(f"w1: local gate {half} != LoRA shard {w1[1].shape[1]} (TP padding?)")
            out[..., :half] = _add(out[..., :half], lora_delta(xd, *_on2(w1, xd), scale))
        if w3 is not None:
            out[..., half:] = _add(out[..., half:], lora_delta(xd, *_on2(w3, xd), scale))
        return out, bias
    gu.forward = types.MethodType(fwd_gu, gu)

    if "w2" in S:
        def fwd_dn(self, x, *args, **kw):
            out, bias = orig_dn(x, *args, **kw)
            if not active():
                return out, bias
            d = _row_parallel_delta(_dense(x), *S["w2"], scale, bool(self.reduce_results))
            return _add(out, d), bias
        dn.forward = types.MethodType(fwd_dn, dn)
