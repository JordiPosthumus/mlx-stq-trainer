"""SFT of the looped DeepSeek core in the looped-Qwen layout (LoopModel, lora_mode='stem'): the port of looped Qwen's
train_loop.py onto the boundary-20 STQ trainer. Rows come from tools/loop_data_build.py (cached boundary-20 entries).

Per optimizer step (looped-Qwen v2/v3 recipe, the defaults of SFTConfig):
  - rows_per_step rows (grad accumulation); each row is a retention row with probability ret_frac;
  - rows go through the model in layer-major micro-batches of rows_per_pass, each micro-batch at ONE depth
    T ~ sample_depth (T in {2..max_train_passes}, P(T=2) = t2_prob; v3 trained {2,3,4} and found T=3/4 gains);
    pass_tokens > 0 forms the micro-batches by a token budget instead (consecutive picks while their tokens sum to
    at most pass_tokens; a longer row goes alone): a pass costs a large fixed amount (every touched expert of layers
    21-39 is decoded once per pass, ~90 s on an M5 Max) plus ~25 ms/token, so short rows share a pass and the
    activation memory (~3 MB/token at T = 3) stays bounded by the budget;
  - supervised row: token-mean CE of the final pass on ids[loss_start:] (deep supervision off: v2/v3 default)
    + 0.5 * lam_kl * sparse top-k KL to the T=1 teacher on the last kl_window targets (v3 --kl-on-all: anchoring every
    supervised row kept looped Qwen's style and stopping calibration);
  - retention row: lam_kl * the same KL over its last kl_window positions, no CE;
  - optional lam_stop * the one-sided </think> guard on thinking rows (v3 Fix 1) and stop_ce_mask_below: no CE on the
    </think> target of a thinking row whose reasoning is shorter than that many tokens (v3: short traces taught early
    stopping);
  - a multi-turn row (tools/loop_data_build.py --source agent:...) carries loss_mask (1 on the assistant tokens) and
    think_spans: CE = the token mean over its supervised tokens (loss_mask / sum), the KL anchor on its last kl_window
    SUPERVISED positions (never on tool results or user text), and the </think> guard and stop_ce_mask_below per think
    span. Rows without loss_mask train exactly as before (row_objective);
  - the T=1 teacher is free: s_0 through the frozen coda (LoopModel.teacher_states);
  - AdamW: entry gates gs/gm at lr * gate_lr_mult without decay, entry mixer A/B at lr with wd, core/coda LoRA at
    lora_lr with wd; linear warmup + cosine to min_lr_ratio; clip 1.0 per group (LoRA vs loop never rescale each other).
    Adam moves a parameter by about its lr per step, so a zero-init gate can reach at most sum_t lr_t: at lr 1e-4 that
    is ~0.017 after 300 steps (tanh blends < 2 % of the looped state in) and the loop arm stays the control in all
    but name. gate_lr_mult (default 20) lifts that ceiling to ~0.33 / ~0.66 at 300 / 600 steps (review 2026-11-27).
Data order and depth draws derive from (seed, step), so a resumed run replays exactly; a resume with another config
or other training rows is refused.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

from . import loop as LP
from . import stqtrain as T


@dataclass
class SFTConfig:
    steps: int = 600
    rows_per_step: int = 2
    rows_per_pass: int = 2
    pass_tokens: int = 0  # > 0: micro-batches by token budget instead of rows_per_pass (module doc)
    max_train_passes: int = 3
    t2_prob: float = 0.65
    ret_frac: float = 0.25
    lr: float = 1e-4
    gate_lr_mult: float = 20.0  # entry gates gs / gm train at lr * gate_lr_mult (see the module doc)
    lora_lr: float = 3e-5
    wd: float = 0.01
    warmup_frac: float = 0.05
    min_lr_ratio: float = 0.1
    clip: float = 1.0
    lam_kl: float = 0.2
    kl_on_all: bool = True
    kl_window: int = 256
    kl_topk: int = 128
    lam_stop: float = 0.0
    stop_ce_mask_below: int = 0
    guard_eos: bool = False  # B': the one-sided guard also on EOS inside thinking (B-200 ended a thought with EOS)
    kl_stride: int = 0  # B': > 0 adds every kl_stride-th (supervised) position to the KL anchor, not only the tail
    long_row_tokens: int = 0  # B': > 0 caps the depth of a micro-batch whose tokens sum past this ...
    long_row_max_passes: int = 2  # ... at this many passes (a 30k-token row at T = 3 does not fit in 128 GB)
    scale: float = 2.0
    seed: int = 0
    control: bool = False  # the matched no-loop control: same core + coda LoRA, same data, trained at T = 1


def pass_groups(picks, rows_per_pass, pass_tokens=0):
    """The step's micro-batches, in pick order: rows_per_pass rows each, or (pass_tokens > 0) consecutive rows while
    their tokens sum to at most pass_tokens (a row over the budget alone)."""
    if pass_tokens <= 0:
        return [picks[i:i + rows_per_pass] for i in range(0, len(picks), rows_per_pass)]
    groups, cur, n = [], [], 0
    for r in picks:
        t = len(r["input_ids"]) - 1
        if cur and n + t > pass_tokens:
            groups.append(cur)
            cur, n = [], 0
        cur.append(r)
        n += t
    return groups + [cur] if cur else groups


def sample_depth(rng, max_train_passes, t2_prob):
    """looped-Qwen v3 train_loop.sample_depth."""
    if max_train_passes <= 2:
        return 2
    r = rng.random()
    p2 = max(0.20, min(0.90, float(t2_prob)))
    if max_train_passes == 3:
        return 2 if r < p2 else 3
    p3 = p2 + 0.70 * (1.0 - p2)
    if max_train_passes == 4:
        return 2 if r < p2 else (3 if r < p3 else 4)
    return 2 if r < p2 else (3 if r < p3 else rng.randint(4, max_train_passes))


def lr_groups(cfg, mult):
    def lr_of(k):
        if LP.is_gate_key(k):
            return cfg.lr * cfg.gate_lr_mult * mult
        return (cfg.lr if k.startswith("loop.entry.") else cfg.lora_lr) * mult
    wd_of = lambda k: 0.0 if LP.is_gate_key(k) else cfg.wd  # noqa: E731
    return lr_of, wd_of


def gate_budget(cfg, steps_done):
    """sum of the gate lr over the first `steps_done` optimizer steps: the most an Adam-trained zero-init gate can have
    moved. gs_mean_abs / gate_budget near 1 = the gate pushed one way every step; near 0 = it is not being used."""
    return sum(LP.cosine_lr(s, cfg.steps, cfg.warmup_frac, cfg.min_lr_ratio) for s in range(steps_done)) \
        * cfg.lr * cfg.gate_lr_mult


def rows_digest(sup, ret):
    """sha256 of the training rows (ids, loss start, kind, </think> position, and a multi-turn row's loss mask and
    think spans) in order: a resume must see the same. A row without loss_mask hashes as it always did."""
    h = hashlib.sha256()
    for tag, rows in (("sup", sup), ("ret", ret)):
        for r in rows:
            rec = [tag, [int(x) for x in r["input_ids"]], int(r["loss_start"]), r.get("kind", "sup"),
                   r.get("think_end")]
            if r.get("loss_mask") is not None:
                rec += [[int(x) for x in r["loss_mask"]], [[int(a), int(b)] for a, b in r.get("think_spans") or []]]
            h.update(json.dumps(rec).encode())
    return h.hexdigest()


def check_row(r):
    """A multi-turn row's mask and spans must fit its ids: mask zero before loss_start, some supervised token after,
    every think span inside the supervised span with its </think> before the end."""
    m = r.get("loss_mask")
    if m is None:
        return
    ids, ls = r["input_ids"], int(r["loss_start"])
    if len(m) != len(ids) or not 1 <= ls < len(ids) or any(m[:ls]) or not any(m[ls:]):
        raise ValueError(f"row {r.get('id')}: loss_mask does not fit input_ids / loss_start")
    for a, b in r.get("think_spans") or []:
        if not ls <= int(a) <= int(b) < len(ids):
            raise ValueError(f"row {r.get('id')}: think span {[a, b]} outside [{ls}, {len(ids)})")


def row_objective(r, cfg):
    """One row's head objective over the targets ids[loss_start:] (relative positions 0..n-1): CE weights, the KL
    positions (the last kl_window of all of them, or of the supervised ones for a masked row), the think spans
    (start, </think> index, reasoning tokens) and the </think>-guard mask (targets inside a think block)."""
    ids, ls = r["input_ids"], int(r["loss_start"])
    n = len(ids) - ls
    sup = r.get("kind", "sup") == "sup"
    mask = r.get("loss_mask")
    if mask is None:
        ce_w = np.full(n, (1.0 / n) if sup else 0.0, np.float32)
        te = r.get("think_end")
        spans = [] if te is None else [(ls, int(te), int(r.get("think_tokens", 0)))]
        rel = np.arange(max(0, n - cfg.kl_window), n)
        if cfg.kl_stride > 0:
            rel = np.union1d(np.arange(0, n, cfg.kl_stride), rel)
        n_sup = n
    else:
        m = np.asarray(mask[ls:], np.float64)
        n_sup = int(m.sum())
        ce_w = (m / n_sup).astype(np.float32) if sup else np.zeros(n, np.float32)
        spans = [(int(a), int(b), int(b) - int(a)) for a, b in r.get("think_spans") or []]
        cand = np.flatnonzero(m)
        rel = cand[max(0, len(cand) - cfg.kl_window):]
        if cfg.kl_stride > 0:
            rel = np.union1d(cand[::cfg.kl_stride], rel)
    if sup and cfg.stop_ce_mask_below:
        for _, e, k in spans:
            if k < cfg.stop_ce_mask_below:
                ce_w[e - ls] = 0.0
    stop_mask = np.zeros(n, bool)
    for a, e, _ in spans:
        stop_mask[a - ls:e - ls] = True
    return {"ls": ls, "n": n, "sup": sup, "ce_w": ce_w, "rel": rel, "spans": spans, "stop_mask": stop_mask,
            "n_sup": n_sup}


class LoopSFT:
    """The training loop over an in-memory LoopModel (stem mode) and row lists (dicts with entry, input_ids,
    loss_start, kind, mode, think_end, think_tokens)."""

    def __init__(self, model, sup_rows, ret_rows, cfg, out, *, log=print):
        if not model.stem:
            raise ValueError("loop SFT trains the stem layout (lora_mode='stem')")
        if not sup_rows:
            raise ValueError("no supervised rows")
        self.m, self.sup, self.ret, self.cfg, self.out, self.log = model, list(sup_rows), list(ret_rows), cfg, \
            Path(out), log
        for r in self.sup + self.ret:
            check_row(r)
        self.none = {L: {} for L in model.layers}
        model.control = bool(cfg.control)
        if model.loop is None:
            model.set_loop(model.new_loop())
        self.opt = T.new_opt(LP.loop_to_tensors(model.loop))
        self.step = 0
        self.stop_id = getattr(model, "stop_id", None)
        self.eos_id = getattr(model, "eos_id", None)
        if cfg.long_row_tokens > 0 and not cfg.control and cfg.long_row_max_passes < 2:
            raise ValueError("long_row_max_passes must be >= 2 (T = 1 trains nothing in stem mode)")
        if cfg.guard_eos and (self.eos_id is None or self.stop_id is None or cfg.lam_stop <= 0):
            raise ValueError("guard_eos needs lam_stop > 0 and the model's stop_id and eos_id")
        self.rows_digest = rows_digest(self.sup, self.ret)
        self._cursors = {0: (0, 0)}

    # ---- data order (deterministic in (seed, step); independent sup/ret cursors so ret draws never skip sup rows)
    def _perm(self, n, epoch, salt):
        return np.random.default_rng([self.cfg.seed, salt, epoch]).permutation(n)

    def _cursors_at(self, step):
        if step in self._cursors:
            return self._cursors[step]
        s0 = max((s for s in self._cursors if s < step), default=0)
        ks, kr = self._cursors[s0]
        for s in range(s0, step):
            rng = random.Random(self.cfg.seed * 1_000_003 + s)
            for _ in range(self.cfg.rows_per_step):
                if bool(self.ret) and rng.random() < self.cfg.ret_frac:
                    kr += 1
                else:
                    ks += 1
            self._cursors[s + 1] = (ks, kr)
        return ks, kr

    def plan(self, step):
        """[(row, depth)] for optimizer step `step`: replayable from the seed alone, visiting 100% of sup and ret."""
        ks, kr = self._cursors_at(step)
        rng = random.Random(self.cfg.seed * 1_000_003 + step)
        picks = []
        for _ in range(self.cfg.rows_per_step):
            use_ret = bool(self.ret) and rng.random() < self.cfg.ret_frac
            if use_ret:
                pool, salt, k = self.ret, 2, kr
                kr += 1
            else:
                pool, salt, k = self.sup, 1, ks
                ks += 1
            perm = self._perm(len(pool), k // len(pool), salt)
            picks.append(pool[int(perm[k % len(pool)])])
        self._cursors[step + 1] = (ks, kr)
        groups = pass_groups(picks, self.cfg.rows_per_pass, self.cfg.pass_tokens)
        out = []
        for g in groups:  # the depth is drawn for every group (the same rng stream with or without the cap)
            d = 1 if self.cfg.control else sample_depth(rng, self.cfg.max_train_passes, self.cfg.t2_prob)
            if (self.cfg.long_row_tokens > 0 and not self.cfg.control  # activation memory ~ the pass's total
                    and sum(len(r["input_ids"]) - 1 for r in g) > self.cfg.long_row_tokens):
                d = min(d, self.cfg.long_row_max_passes)
            out.append((g, d))
        return out

    # ---- objective
    def _head(self, rows, metrics):
        cfg, m = self.cfg, self.m

        def head_fn(i, h, pre, teacher):
            r = rows[i]
            o = row_objective(r, cfg)
            ids, ls, n, sup = r["input_ids"], o["ls"], o["n"], o["sup"]
            w_kl = cfg.lam_kl * (0.5 if sup else 1.0)
            want_kl = w_kl > 0 and (not sup or cfg.kl_on_all)
            thinks = bool(o["spans"])
            kl = stop = None
            if want_kl or (cfg.lam_stop > 0 and thinks):
                rel = o["rel"]
                guard = cfg.lam_stop > 0 and thinks and self.stop_id is not None
                gids = (self.stop_id, self.eos_id) if cfg.guard_eos else (self.stop_id,)
                pos = np.arange(n) if guard else rel
                idx, lp, ex = LP.teacher_topk(m, teacher[0], teacher[1], pos + ls - 1, k=cfg.kl_topk,
                                              extra_ids=gids if guard else ())
                if want_kl:
                    sel = mx.array(np.searchsorted(pos, rel).astype(np.int32))
                    kl = {"rel": rel, "idx": idx[sel], "lp": lp[sel], "w": w_kl}
                if guard and cfg.guard_eos:
                    stop = {"ids": list(gids), "mask": o["stop_mask"], "ref": ex, "w": cfg.lam_stop}
                elif guard:
                    stop = {"id": self.stop_id, "mask": o["stop_mask"], "ref": ex[:, 0], "w": cfg.lam_stop}
            dh, dpre, info = LP.head_ce_kl(m, h, pre, ids, ls, ce_w=o["ce_w"], kl=kl, stop=stop)
            metrics.append({"kind": r.get("kind", "sup"), "ce": info["ce_sum"], "kl": info["kl_mean"],
                            "stop": info["stop_mean"], "tokens": len(ids) - 1, "sup_tokens": o["n_sup"]})
            return dh, dpre, {}
        return head_fn

    def need_teacher(self):
        return self.cfg.lam_kl > 0 or self.cfg.lam_stop > 0

    # ---- one optimizer step
    def train_step(self):
        cfg, m = self.cfg, self.m
        t0 = time.perf_counter()
        acc, metrics, depths = None, [], []
        for rows, depth in self.plan(self.step):
            m.passes = depth
            depths.append(depth)
            res = m.rows_grads_fn(rows, self.none, cfg.scale, self._head(rows, metrics), teacher=self.need_teacher())
            for _, info in res:
                if info["route_flips_recompute"]:
                    raise RuntimeError("router replay mismatch on recompute")
                g = info["loop_grads"]
                acc = g if acc is None else {k: (acc[k] + g[k]).astype(np.float32) for k in acc}
        mult = LP.cosine_lr(self.step, cfg.steps, cfg.warmup_frac, cfg.min_lr_ratio)
        lr_of, wd_of = lr_groups(cfg, mult)
        params = LP.loop_to_tensors(m.loop)
        sq = {"entry": 0.0, "lora": 0.0}
        for k, v in acc.items():
            sq["entry" if k.startswith("loop.entry.") else "lora"] += float(np.sum((v / cfg.rows_per_step) ** 2))
        new, self.opt, st = LP.clip_and_adam_groups(params, acc, cfg.rows_per_step, self.opt, lr_of=lr_of,
                                                    group_of=lambda k: "gate" if k.startswith("loop.entry.") else "lora",
                                                    wd_of=wd_of, clip=cfg.clip)
        m.set_loop(LP.tensors_to_loop(new, m.spec))
        m.passes = 1 if cfg.control else m.spec.passes
        self.step += 1
        sup = [x for x in metrics if x["kind"] == "sup"]
        rec = {"event": "step", "step": self.step, "depths": depths, "lr_mult": mult,
               "ce": float(np.mean([x["ce"] for x in sup])) if sup else None,
               "kl": float(np.mean([x["kl"] for x in metrics])), "stop": float(np.mean([x["stop"] for x in metrics])),
               "rows": len(metrics), "ret_rows": len(metrics) - len(sup), "tokens": sum(x["tokens"] for x in metrics),
               "grad_norm": st["grad_norm"], "grad_norm_entry": math.sqrt(sq["entry"]),
               "grad_norm_lora": math.sqrt(sq["lora"]), "t_step_s": time.perf_counter() - t0,
               "peak_gb": mx.get_peak_memory() / 1e9, "entry": LP.entry_stats(m.loop)}
        budget = gate_budget(cfg, self.step)
        rec["gate_budget"] = budget
        for e in rec["entry"].values():
            e["gs_budget_frac"] = e["gs_mean_abs"] / budget if budget > 0 else None
        return rec

    # ---- checkpoints
    def save(self, extra=None):
        d = self.out / "ckpt" / f"step-{self.step:06d}"
        d.mkdir(parents=True, exist_ok=False)
        LP.save_loop(d / "loop", self.m.spec, self.m.loop, training={"step": self.step, "cfg": asdict(self.cfg)})
        opt_t = {f"m.{k}": v for k, v in self.opt["m"].items()} | {f"v.{k}": v for k, v in self.opt["v"].items()}
        osha = T.save_tensors(opt_t, d / "optimizer.safetensors")
        (d / "state.json").write_text(json.dumps({"step": self.step, "adam_t": self.opt["t"],
                                                  "optimizer_sha256": osha, "cfg": asdict(self.cfg),
                                                  "rows_digest": self.rows_digest, **(extra or {})}, indent=1) + "\n")
        return d

    def load(self, ckpt):
        d = Path(ckpt)
        st = json.loads((d / "state.json").read_text())
        if T.file_sha256(d / "optimizer.safetensors") != st["optimizer_sha256"]:
            raise ValueError(f"{d}: optimizer sha256 mismatch")
        spec, loop = LP.load_loop(d / "loop")
        if spec != self.m.spec:
            raise ValueError(f"{d}: loop spec {spec} != {self.m.spec}")
        saved, now = st.get("cfg") or {}, asdict(self.cfg)
        saved = {**{k: v for k, v in asdict(SFTConfig()).items() if k not in saved}, **saved}  # fields added later
        diff = {k: (saved.get(k), now.get(k)) for k in sorted(set(saved) | set(now)) if saved.get(k) != now.get(k)}
        if diff:  # e.g. the control resumed without --control would silently train a hybrid
            raise ValueError(f"{d}: resume config differs from the checkpoint's (saved, now): {diff}")
        if st.get("rows_digest") != self.rows_digest:
            raise ValueError(f"{d}: resume rows differ from the checkpoint's (rows_digest {st.get('rows_digest')} != "
                             f"{self.rows_digest}): same rows files, --val-rows and order are required")
        self.m.set_loop(loop)
        ot = T.load_tensors(d / "optimizer.safetensors")
        keys = set(LP.loop_to_tensors(loop))
        self.opt = {"t": int(st["adam_t"]), "m": {k: ot[f"m.{k}"] for k in keys}, "v": {k: ot[f"v.{k}"] for k in keys}}
        self.step = int(st["step"])
        return st

    def run(self, until, *, ckpt_every=100, on_step=None):
        while self.step < until:
            rec = self.train_step()
            self.log(rec)
            # checkpoint BEFORE on_step (val / probe val, up to ~45 min): benchmarks can start on it at once, and a crash
            # or stop during the val never loses the step's weights (the val does not change them)
            if self.step % ckpt_every == 0 or self.step == until:
                self.log({"event": "ckpt", "step": self.step, "dir": str(self.save())})
            if on_step:
                on_step(rec)


def val_nll(model, rows, depths, scale=2.0, batch=2, *, zero_gates=False, batch_tokens=0, ablate=None, pos_edges=None,
            by_pos=None):
    """Mean supervised NLL (a masked row: over its loss_mask tokens) of held-out rows at each depth (T = 1 is the stock
    model in stem mode). zero_gates: the same model with every entry gate at 0 (LP.zero_loop) - the within-run
    ablation: at T >= 2 it is the trained core + coda LoRA without the looped state, so nll(gates 0) - nll(trained) is
    what the loop itself contributes. batch_tokens > 0 batches the rows by token budget (pass_groups) instead of `batch`
    rows: each forward pays the per-pass expert decode once, and rows go through a layer one by one either way.
    ablate: any loop -> loop map applied for this call only (LP.anchor_only_loop: the looped state cut out, the
    entry's anchor adapter kept); zero_gates is ablate=LP.zero_loop.
    by_pos (a dict, B'): also fills by_pos[T] = {"a-b": token-weighted mean NLL of the supervised targets at absolute
    positions a..b} for the buckets cut at pos_edges (e.g. 8192, 16384: where B-200 never trained past ~15k)."""
    out, none = {}, {L: {} for L in model.layers}
    edges = [0, *sorted(int(e) for e in (pos_edges or ())), 1 << 30]
    keep, keep_loop = model.passes, model.loop
    if zero_gates:
        ablate = LP.zero_loop
    if ablate is not None:
        model.set_loop(ablate(keep_loop))
    try:
        for t in depths:
            model.passes = t
            vals, bsum, bcnt = [], np.zeros(len(edges) - 1), np.zeros(len(edges) - 1)
            for grp in pass_groups(rows, batch, batch_tokens):
                for r, lp in zip(grp, model.logprobs_batched(grp, none, scale)):
                    lp = np.asarray(lp, np.float64)
                    ls = int(r["loss_start"])
                    pos = np.arange(ls, ls + len(lp))  # absolute position of each target
                    if r.get("loss_mask") is not None:  # multi-turn: the supervised (assistant) tokens only
                        sel = np.asarray(r["loss_mask"][ls:], bool)
                        lp, pos = lp[sel], pos[sel]
                    vals.append(float(-np.mean(lp)))
                    if by_pos is not None:
                        b = np.searchsorted(edges, pos, side="right") - 1
                        np.add.at(bsum, b, -lp)
                        np.add.at(bcnt, b, 1)
            out[int(t)] = float(np.mean(vals)) if vals else None
            if by_pos is not None:
                by_pos[int(t)] = {f"{edges[i]}-{edges[i + 1] - 1 if i + 2 < len(edges) else 'end'}":
                                  (float(bsum[i] / bcnt[i]) if bcnt[i] else None) for i in range(len(edges) - 1)}
    finally:
        model.passes = keep
        if ablate is not None:
            model.set_loop(keep_loop)
    return out


def estimate(times, steps):
    """The estimation-postmortem rule: project from the p90 of real step times, plus 15 %."""
    t = np.asarray(times, np.float64)
    p50, p90 = float(np.percentile(t, 50)), float(np.percentile(t, 90))
    return {"p50_s": p50, "p90_s": p90, "projected_h": math.ceil(steps * p90 * 1.15 / 360) / 10}
