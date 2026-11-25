"""Looped core for the boundary-20 trainer (B20 + loop): a span of the ratio-1 consumer layers 21-39 runs T times.

Why this span loops cleanly: every layer >= 21 reads the ONE compressed KV that the frozen layers <= 20 wrote (plus its
own 128-row window and the top-512 selection of the latest index source). Re-running a core span changes no KV: a pass
only re-reads it, and an index source inside the core (24, 28, 32, 36) re-selects from the refined state.

Chain for T passes over core [c, e) inside the trained layers (prelude = trained layers < c, coda = trained layers >= e):

    h_c = prelude(load_row(entry))                     anchor = (h_c, pre_c)        pass 0: core(anchor)
    pass p >= 1:  x_p = Entry_p(anchor_h, s_{p-1})     pre_lag = anchor's pre       s_p = core_p(x_p, pre_c)
    head(coda(s_{T-1}))

Entry_p is the looped-Qwen v2 WorkspaceEntry applied per hyper-connection stream (fp32 inside, rounded once):
    s_hat = rms_match(rms_norm(s), a);  delta = (concat[rms_norm(s), rms_norm(a)] @ A) @ B
    x = a + tanh(gs) * (s_hat - a) + gm * delta              gs, gm: [hc, D] zero-init; A [2D, r], B [r, D] small
With gs = gm = 0 the entry returns the anchor bit for bit (the forward short-circuits to it), so pass p >= 1 repeats pass
0's computation exactly and T = 2 at init is the base/B20 model bitwise (tests/test_loop.py). dL/dgs != 0 at step 0.

Core LoRA per pass: "tied" (every pass uses the trained layer's own LoRA, the gradient summed over passes: a true
recurrence whose parameter count is B20's plus the entries) or "separate" (passes >= 1 use their own copy, the looped
Qwen layout). Pass p >= T_trained reuses the last trained pass's parameters (depth extrapolation at eval).

The backward is the manual layer-major chain of block.Layer (per-visit stores keep each visit's routes and selection),
with back-propagation through passes: d s_{p-1} comes from Entry_p's VJP, d anchor sums pass 0's and every entry's.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

from . import block
from . import stqtrain as T
from .block import Layer
from .suffix import row_head_tokens

ENTRY_EPS = 1e-6
ENTRY_NAMES = ("gs", "gm", "a", "b")
LOOP_FORMAT = "exl3-mlx-dsv41-loop-v1"
ENTRY_TOKEN_CHUNK = 512


# ---------------------------------------------------------------------------------------------------------------- spec
@dataclass(frozen=True)
class LoopSpec:
    core_start: int
    core_end: int  # exclusive
    passes: int = 2  # trained passes (T >= 2)
    lora_mode: str = "tied"  # tied | separate
    entry_rank: int = 64
    seed: int = 4242

    @property
    def core(self):
        return tuple(range(int(self.core_start), int(self.core_end)))

    def check(self, layers):
        layers = tuple(int(L) for L in layers)
        if self.lora_mode not in ("tied", "separate"):
            raise ValueError(f"lora_mode {self.lora_mode!r}: tied | separate")
        if int(self.passes) < 2:
            raise ValueError("a loop trains at least 2 passes")
        if int(self.entry_rank) < 1:
            raise ValueError("entry_rank >= 1")
        if not self.core or any(L not in layers for L in self.core):
            raise ValueError(f"core {self.core_start}..{self.core_end - 1} must lie inside the trained layers {layers}")
        return self

    def split(self, layers):
        layers = tuple(int(L) for L in layers)
        return (tuple(L for L in layers if L < self.core_start), self.core,
                tuple(L for L in layers if L >= self.core_end))

    def to_json(self):
        return asdict(self)

    @classmethod
    def from_json(cls, d):
        return cls(**{k: d[k] for k in ("core_start", "core_end", "passes", "lora_mode", "entry_rank", "seed")})


# ---------------------------------------------------------------------------------------------------------------- entry
def _rms(x):
    return mx.sqrt(mx.mean(x * x, axis=-1, keepdims=True) + ENTRY_EPS)


def entry_apply(anchor, s, gs, gm, a, b):
    """Workspace entry per stream: anchor, s [S, hc, D] (bf16) -> [S, hc, D] in anchor's dtype (fp32 inside)."""
    af, sf = anchor.astype(mx.float32), s.astype(mx.float32)
    ns, na = sf / _rms(sf), af / _rms(af)
    s_hat = ns * (_rms(af) / _rms(ns))
    delta = (mx.concatenate([ns, na], axis=-1) @ a) @ b
    out = af + mx.tanh(gs) * (s_hat - af) + gm * delta
    return out.astype(anchor.dtype)


def entry_is_zero(e):
    return not (bool(mx.any(e["gs"] != 0).item()) or bool(mx.any(e["gm"] != 0).item()))


def entry_forward(anchor, s, e, *, zero=None, chunk=ENTRY_TOKEN_CHUNK):
    """Token-chunked entry (every op is per token). zero=True returns the anchor itself (exact identity)."""
    if zero if zero is not None else entry_is_zero(e):
        return anchor
    parts = [entry_apply(anchor[c0:c0 + chunk], s[c0:c0 + chunk], e["gs"], e["gm"], e["a"], e["b"])
             for c0 in range(0, anchor.shape[0], chunk)]
    out = mx.concatenate(parts, axis=0)
    mx.eval(out)
    return out


def entry_vjp(anchor, s, e, d_out, *, chunk=ENTRY_TOKEN_CHUNK):
    """(d anchor, d s, {name: d param fp32}) of entry_apply given d_out (anchor's dtype), token-chunked; the parameter
    grads are summed over chunks in fp32."""
    da_parts, ds_parts, acc = [], [], None
    for c0 in range(0, anchor.shape[0], chunk):
        prim = [anchor[c0:c0 + chunk], s[c0:c0 + chunk], e["gs"], e["gm"], e["a"], e["b"]]
        _, g = mx.vjp(lambda a_, s_, gs, gm, A, B: entry_apply(a_, s_, gs, gm, A, B), prim, [d_out[c0:c0 + chunk]])
        mx.eval(*g)
        da_parts.append(g[0])
        ds_parts.append(g[1])
        pg = [x.astype(mx.float32) for x in g[2:]]
        acc = pg if acc is None else [x + y for x, y in zip(acc, pg)]
    mx.eval(*acc)
    return mx.concatenate(da_parts, axis=0), mx.concatenate(ds_parts, axis=0), dict(zip(ENTRY_NAMES, acc))


# ---------------------------------------------------------------------------------------------------------------- params
def init_loop(spec, lora, hidden, hc_mult=4):
    """Fresh loop parameters from numpy PCG64(spec.seed) (B20's own init draw is untouched): per extra pass q, gs = gm =
    0 [hc, D], A ~ N(0, 1/(2D)) [2D, r], B ~ N(0, 1e-6) [r, D] (the looped-Qwen v2 entry init). separate mode: each pass
    q starts as an exact copy of the core layers' LoRA (so pass q repeats pass 0 until the gates open)."""
    g = np.random.default_rng(int(spec.seed))
    r = int(spec.entry_rank)
    entry = {}
    for q in range(1, int(spec.passes)):
        a = (g.standard_normal((2 * hidden, r)) / math.sqrt(2 * hidden)).astype(np.float32)
        b = (g.standard_normal((r, hidden)) * 1e-3).astype(np.float32)
        entry[q] = {"gs": mx.zeros((hc_mult, hidden), dtype=mx.float32),
                    "gm": mx.zeros((hc_mult, hidden), dtype=mx.float32), "a": mx.array(a), "b": mx.array(b)}
    loop = {"entry": entry}
    if spec.lora_mode == "separate":
        loop["lora"] = {q: {L: {s: tuple(mx.array(np.array(x)) for x in ab) for s, ab in lora[L].items()}
                            for L in spec.core} for q in range(1, int(spec.passes))}
    return loop


def loop_to_tensors(loop):
    """{flat key: fp32 numpy}: loop.entry.p<q>.<gs|gm|a|b> and (separate) loop.p<q>.<adapter key>."""
    out = {}
    for q, e in loop["entry"].items():
        for k in ENTRY_NAMES:
            out[f"loop.entry.p{int(q)}.{k}"] = np.array(e[k], np.float32)
    for q, d in (loop.get("lora") or {}).items():
        for k, v in T.lora_to_tensors(d).items():
            out[f"loop.p{int(q)}.{k}"] = v
    return out


def lora_from_flat(tensors, layers):
    """{adapter key: array} -> {L: {site: (a, b)}} for the attention + shared-expert sites present among the keys
    (wo_a groups counted from the keys, not assumed); the inverse of stqtrain.lora_to_tensors on those sites."""
    out = {}
    for L in layers:
        d = {}
        for s in block.SITES:
            if s == "wo_a":
                pre = f"blocks.{L}.attn.linears.wo_a.g"
                gs = sorted({int(k[len(pre):].split(".")[0]) for k in tensors if k.startswith(pre)})
                if gs:
                    d[s] = (mx.array(np.stack([tensors[T.adapter_key(L, s, "a", g)] for g in gs])),
                            mx.array(np.stack([tensors[T.adapter_key(L, s, "b", g)] for g in gs])))
            elif T.adapter_key(L, s, "a") in tensors:
                d[s] = (mx.array(tensors[T.adapter_key(L, s, "a")]), mx.array(tensors[T.adapter_key(L, s, "b")]))
        out[L] = d
    return out


def tensors_to_loop(tensors, spec, sites=None):
    """Inverse of loop_to_tensors for `spec`; refuses a missing or extra tensor."""
    entry = {}
    for q in range(1, int(spec.passes)):
        entry[q] = {k: mx.array(tensors[f"loop.entry.p{q}.{k}"]) for k in ENTRY_NAMES}
    loop = {"entry": entry}
    if spec.lora_mode == "separate":
        loop["lora"] = {}
        for q in range(1, int(spec.passes)):
            pre = f"loop.p{q}."
            sub = {k[len(pre):]: v for k, v in tensors.items() if k.startswith(pre)}
            loop["lora"][q] = lora_from_flat(sub, spec.core)
    if set(loop_to_tensors(loop)) != set(tensors):
        raise ValueError(f"loop tensors do not match spec {spec}: extra/missing "
                         f"{sorted(set(tensors) ^ set(loop_to_tensors(loop)))[:6]}")
    return loop


def is_loop_key(k):
    return k.startswith("loop.")


def entry_stats(loop):
    out = {}
    for q, e in loop["entry"].items():
        gs, gm = np.array(e["gs"], np.float32), np.array(e["gm"], np.float32)
        out[f"p{q}"] = {"gs_absmax": float(np.abs(gs).max()), "gs_mean_abs": float(np.abs(gs).mean()),
                        "gm_absmax": float(np.abs(gm).max()), "gm_mean_abs": float(np.abs(gm).mean()),
                        "b_norm": float(np.linalg.norm(np.array(e["b"], np.float32)))}
    return out


def save_loop(directory, spec, loop, *, training=None):
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=False)
    tensors = loop_to_tensors(loop)
    for k, t in tensors.items():
        if not np.isfinite(t).all():
            raise ValueError(f"{k}: loop tensors must be finite")
    sha = T.save_tensors(tensors, d / "loop.safetensors")
    cfg = {"format": LOOP_FORMAT, "loop_sha256": sha, "spec": spec.to_json(), "training": training or {},
           "entry": "per hc stream: x = a + tanh(gs) * (rms_match(rms_norm(s), a) - a) + gm * (concat[rms_norm(s), "
                    "rms_norm(a)] @ A @ B); pre_lag of every pass = the anchor's",
           "pass_lora": spec.lora_mode}
    (d / "loop_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    return cfg


def load_loop(directory, sites):
    d = Path(directory)
    cfg = json.loads((d / "loop_config.json").read_text())
    if cfg.get("format") != LOOP_FORMAT:
        raise ValueError(f"{d}: format {cfg.get('format')} != {LOOP_FORMAT}")
    if T.file_sha256(d / "loop.safetensors") != cfg["loop_sha256"]:
        raise ValueError(f"{d}: loop.safetensors sha256 mismatch")
    spec = LoopSpec.from_json(cfg["spec"])
    return spec, tensors_to_loop(T.load_tensors(d / "loop.safetensors"), spec, sites)


def zero_loop(loop):
    """The same structure with the entry gates at zero (the loop becomes the identity; references / ablations)."""
    out = {"entry": {q: dict(e, gs=mx.zeros(e["gs"].shape, dtype=mx.float32),
                             gm=mx.zeros(e["gm"].shape, dtype=mx.float32)) for q, e in loop["entry"].items()}}
    if "lora" in loop:
        out["lora"] = loop["lora"]
    return out


# ---------------------------------------------------------------------------------------------------------------- optimizer
def clip_and_adam_groups(params, grads_sum, n_div, opt, *, lr_of, group_of=None, clip=1.0, b1=0.9, b2=0.999,
                         eps=1e-8):
    """T.clip_and_adam with a per-key learning rate (lr_of(key)) and optional per-group clipping (group_of(key) ->
    hashable; None = one global norm). Identical arithmetic per group, so one group and a constant lr_of reproduce
    T.clip_and_adam bit for bit, and with group_of = is_loop_key the LoRA keys get exactly B20's clipped update (the
    loop's own gradient never rescales them)."""
    keys = sorted(params)
    g = {k: (grads_sum[k] / np.float32(n_div)).astype(np.float32) for k in keys}
    if not all(np.isfinite(g[k]).all() for k in keys):
        raise FloatingPointError("non-finite gradient; optimizer not updated")
    total = math.sqrt(sum(float(np.sum(g[k] * g[k], dtype=np.float32)) for k in keys))
    grp = (lambda k: None) if group_of is None else group_of
    scales = {}
    for gk in sorted({grp(k) for k in keys}, key=str):
        ks = [k for k in keys if grp(k) == gk]
        norm = math.sqrt(sum(float(np.sum(g[k] * g[k], dtype=np.float32)) for k in ks))
        scales[gk] = min(clip / (norm + 1e-6), 1.0)
        if scales[gk] < 1.0:
            for k in ks:
                g[k] = (g[k] * np.float32(scales[gk])).astype(np.float32)
    scale = scales.get(False, scales.get(None, 1.0))
    t = opt["t"] + 1
    c2 = np.float32(1) / np.sqrt(np.float32(1) - np.float32(b2) ** np.float32(t))
    new = {}
    for k in keys:
        c1 = np.float32(lr_of(k)) / (np.float32(1) - np.float32(b1) ** np.float32(t))
        m = opt["m"][k] * np.float32(b1) + np.float32(1 - b1) * g[k]
        v = opt["v"][k] * np.float32(b2) + np.float32(1 - b2) * (g[k] * g[k])
        opt["m"][k], opt["v"][k] = m.astype(np.float32), v.astype(np.float32)
        new[k] = (params[k] - (c1 * m) / (np.sqrt(v) * c2 + np.float32(eps))).astype(np.float32)
        if not np.isfinite(new[k]).all():
            raise FloatingPointError(f"non-finite updated parameter {k}")
    opt["t"] = t
    raw = {k: (grads_sum[k] / np.float32(n_div)).astype(np.float32) for k in keys}
    sq = {is_l: math.sqrt(sum(float(np.sum(raw[k] * raw[k], dtype=np.float32)) for k in keys if is_loop_key(k) == is_l))
          for is_l in (False, True)}
    return new, opt, {"grad_norm": total, "clip_scale": scale, "clip_scale_loop": scales.get(True),
                      "grad_norm_lora": sq[False], "grad_norm_loop": sq[True]}


# ---------------------------------------------------------------------------------------------------------------- grads
def _add(a, b):
    if a is None:
        return b
    if isinstance(b, dict):
        return {k: _add(a.get(k), v) for k, v in b.items()} | {k: v for k, v in a.items() if k not in b}
    if isinstance(b, (tuple, list)):
        return tuple(_add(x, y) for x, y in zip(a, b))
    return a + b


# ---------------------------------------------------------------------------------------------------------------- model
class LoopModel(T.Model):
    """stqtrain.Model with the looped core. self.loop holds the loop parameters ({'entry': {q: {...}}, 'lora': ...});
    self.passes is the forward depth (the trained spec.passes by default; 1 = the plain model). The methods the B20
    trainer and its reader call (rows_grads, logprob, logprobs_batched, forward, load_row) keep their signatures."""

    def __init__(self, pack, spec, **kw):
        super().__init__(pack, **kw)
        self._init_loop(spec)

    def _init_loop(self, spec):
        spec.check(self.layers)
        self.spec = spec
        self.prelude, self.core, self.coda = spec.split(self.layers)
        self.loop = None
        self.passes = int(spec.passes)
        self.keep_ffn_side = True
        self._zero = {}

    @classmethod
    def from_parts(cls, spec, *, cfg, layers, weights, head, norm, load_row, boundary=20, spec_layers=(),
                   spec_kv_source=None, kv_ratio=1, spec_weights=None):
        """A LoopModel over in-memory weights (tests: synthetic block.Layer weights; no pack)."""
        m = cls.__new__(cls)
        m.cfg, m.layers, m.weights, m.head, m.norm = cfg, tuple(int(L) for L in layers), weights, head, norm
        m.boundary, m.kv_ratio, m.spec_layers = int(boundary), kv_ratio, tuple(spec_layers)
        m.spec_kv_source, m.spec_weights = spec_kv_source, spec_weights or {}
        m.load_row = load_row
        m._init_loop(spec)
        return m

    # ---- parameters
    def set_loop(self, loop):
        self.loop = loop
        self._zero = {q: entry_is_zero(e) for q, e in loop["entry"].items()}
        return self

    def _q(self, p):
        return min(int(p), int(self.spec.passes) - 1)

    def _lora_for(self, lora, L, p):
        if p == 0 or L not in self.core or self.spec.lora_mode == "tied":
            return lora[L]
        return self.loop["lora"][self._q(p)][L]

    def _need_loop(self):
        if self.passes > 1 and self.loop is None:
            raise ValueError("passes > 1 needs set_loop(params)")

    # ---- chain
    def _forward_rows(self, hs, pres, state, lora, scale, keep):
        """Layer-major looped chain over a sub-batch. Returns (h_last, pre_last, ctx); ctx holds the per-visit stores
        (keep=True) for the backward."""
        self._need_loop()
        visits, m_prev = [], {}

        def run(L, p, hs, pres):
            layer = Layer(self.weights[L], scale, keep_ffn_side=self.keep_ffn_side if keep else False)
            outs, nxt, store = layer.forward(hs, pres, self._lora_for(lora, L, p), state)
            if keep:
                visits.append((L, p, hs, pres, store, layer))
            return outs, nxt

        for L in self.prelude:
            hs, pres = run(L, 0, hs, pres)
        anchor_h, anchor_pre = hs, pres
        sel0 = list(state["selected"])  # the selection the core's first layer read on pass 0
        for p in range(self.passes):
            if p:
                q = self._q(p)
                if keep:
                    m_prev[p] = hs
                e = self.loop["entry"][q]
                hs = [entry_forward(anchor_h[r], hs[r], e, zero=self._zero[q]) for r in range(len(hs))]
                pres = anchor_pre
                state["selected"] = list(sel0)
            for L in self.core:
                hs, pres = run(L, p, hs, pres)
        for L in self.coda:
            hs, pres = run(L, 0, hs, pres)
        return hs, pres, {"visits": visits, "anchor": (anchor_h, anchor_pre), "m_prev": m_prev}

    def _backward_rows(self, ctx, lora, scale, state, d_out, d_pre):
        """Reverse of _forward_rows. Returns (per-row LoRA grads {L: {site: (da, db)}}, per-row loop grads (nested))."""
        n = len(d_out)
        per = [dict() for _ in range(n)]
        lg = [{"entry": {}, "lora": {}} for _ in range(n)]
        visits = ctx["visits"]
        anchor_h, anchor_pre = ctx["anchor"]
        idx = [len(visits)]

        def back(d_out, d_pre):
            idx[0] -= 1
            L, p, hs, pres, store, layer = visits[idx[0]]
            visits[idx[0]] = None
            d_h, d_p, rg = layer.backward(hs, pres, self._lora_for(lora, L, p), state, store, d_out, d_pre,
                                          per_row=True)
            for r, g in enumerate(rg):
                if p == 0 or L not in self.core or self.spec.lora_mode == "tied":
                    per[r][L] = _add(per[r].get(L), g)
                else:
                    q = self._q(p)
                    d = lg[r]["lora"].setdefault(q, {})
                    d[L] = _add(d.get(L), g)
            return d_h, d_p

        for _ in self.coda:
            d_out, d_pre = back(d_out, d_pre)
        da_h, da_pre = [None] * n, [None] * n
        for p in reversed(range(self.passes)):
            for _ in self.core:
                d_out, d_pre = back(d_out, d_pre)
            for r in range(n):  # pass p's input pre_lag is the anchor's
                da_pre[r] = d_pre[r] if da_pre[r] is None else da_pre[r] + d_pre[r]
            if p == 0:
                for r in range(n):
                    da_h[r] = d_out[r] if da_h[r] is None else da_h[r] + d_out[r]
                break
            q = self._q(p)
            e = self.loop["entry"][q]
            d_prev = []
            for r in range(n):
                dah, dsr, gp = entry_vjp(anchor_h[r], ctx["m_prev"][p][r], e, d_out[r])
                da_h[r] = dah if da_h[r] is None else da_h[r] + dah
                lg[r]["entry"][q] = _add(lg[r]["entry"].get(q), gp)
                d_prev.append(dsr)
            d_out, d_pre = d_prev, None  # pass p-1's last ffn_pre feeds nothing (every pass reads the anchor's pre)
        d_out, d_pre = da_h, da_pre
        mx.eval(*d_out, *d_pre)
        for _ in self.prelude:
            d_out, d_pre = back(d_out, d_pre)
        if idx[0] != 0:
            raise AssertionError(f"backward left {idx[0]} visits")
        return per, lg

    def _loop_grads_np(self, lgr):
        """A row's nested loop grads -> {flat key: fp32 numpy} with every loop key present (zeros where untouched)."""
        full = {k: np.zeros_like(v) for k, v in loop_to_tensors(self.loop).items()}
        for q, d in lgr["entry"].items():
            for k in ENTRY_NAMES:
                full[f"loop.entry.p{q}.{k}"] = np.array(d[k], np.float32)
        for q, d in lgr["lora"].items():
            for k, v in T.lora_to_tensors(d).items():
                full[f"loop.p{q}.{k}"] = v
        return full

    # ---- the Model interface the trainer / reader use
    def forward(self, row, lora, scale, *, keep=True):
        h, pre, state = self.load_row(row["entry"], len(row["input_ids"]) - 1, self._comp_for(lora, scale))
        hs, pres, ctx = self._forward_rows([h], [pre], state, lora, scale, keep)
        return hs[0], pres[0], ctx, state

    def final_states(self, rows, lora, scale):
        """Forward-only (h_last, pre_last) per row, layer-major (the eval scorer's entry point)."""
        hs, pres, state = self._load_rows(rows, self._comp_for(lora, scale))
        hs, pres, _ = self._forward_rows(hs, pres, state, lora, scale, keep=False)
        return hs, pres

    def logprobs_batched(self, rows, lora, scale):
        hs, pres = self.final_states(rows, lora, scale)
        out = []
        for i, r in enumerate(rows):
            nll, _, _, _, _ = row_head_tokens(hs[i], pres[i], self.norm, self.cfg["rms_norm_eps"], r["input_ids"],
                                              r["loss_start"], self.head, lambda x: np.zeros_like(x))
            out.append(-nll)
        return out

    def rows_grads(self, rows, lora, scale, token_scale_fns):
        """Looped twin of Model.rows_grads: [(LoRA grads, info)] per row; info['loop_grads'] = {flat key: fp32}."""
        comp = self._comp_for(lora, scale)
        hs, pres, state = self._load_rows(rows, comp)
        if comp is not None:
            state["d_shared_kv"] = [mx.zeros(kv.shape, dtype=mx.float32) for kv in state["shared_kv"]]
        hs, pres, ctx = self._forward_rows(hs, pres, state, lora, scale, keep=True)
        d_out, d_pre, infos = [], [], []
        for i, r in enumerate(rows):
            nll, nll_sum, dh, dpre, cot = row_head_tokens(hs[i], pres[i], self.norm, self.cfg["rms_norm_eps"],
                                                          r["input_ids"], r["loss_start"], self.head,
                                                          token_scale_fns[i])
            mx.eval(dh, dpre)
            d_out.append(dh)
            d_pre.append(dpre)
            infos.append({"logp": -nll, "nll_sum": nll_sum, "cot": cot})
        routes = {}
        for L, p, _, _, store, _ in ctx["visits"]:  # the last visit of a layer (the final pass) names its routes
            routes[L] = store["idx"]
        flips0 = block.STATS["route_flips_recompute"]
        per, lg = self._backward_rows(ctx, lora, scale, state, d_out, d_pre)
        if comp is not None:
            for i in range(len(rows)):
                per[i].setdefault(self.spec_kv_source, {})[T.COMP] = self._comp_grads(comp, state["comp_x"][i],
                                                                                       state["d_shared_kv"][i])
            self.last_d_shared_kv = state.pop("d_shared_kv")
        flips = block.STATS["route_flips_recompute"] - flips0
        out = []
        for i in range(len(rows)):
            infos[i].update(route_flips_recompute=flips, loop_grads=self._loop_grads_np(lg[i]) if self.loop else {},
                            route_idx={L: np.array(v[i]).astype(np.int16) for L, v in routes.items()})
            out.append((per[i], infos[i]))
        return out

    def row_grads(self, row, lora, scale, token_scale_fn):
        return self.rows_grads([row], lora, scale, [token_scale_fn])[0]

    def routing(self, row, lora, scale):
        raise NotImplementedError("the routing dump is not loop-aware")
