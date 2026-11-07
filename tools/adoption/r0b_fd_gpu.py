"""GPU validation for the round-0b pin (PLAN_ROUND0B_v3.1 6.2 #11), outside the pinned tree (imports tree-r0b):
FD of the WRITTEN 0b loss along random LoRA-B directions vs the coupled-path gradient (ipo_step_grads), on real entries
at a nonzero-B point (the r0-main-2 export, so |c| is away from the anchor kink), two step sizes; and the 8(b) check:
the pin's code-span c_r at the r0-main-2 export == r0-main-2's per-row dbar_code bitwise (>= 1 row per role/class).
  python r0b_fd_gpu.py --tree ~/kforge-mlxtrainer/tree-r0b --pack .. --entries .. --data <rows> --ref-dir <r0-ref>
         --adapter <r0-main-2 export dir> --delivery <r0-main-2 delivery.json> --groups 2 --out <json>"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
for k in ("tree", "pack", "entries", "data", "ref_dir", "adapter", "delivery", "out"):
    ap.add_argument("--" + k.replace("_", "-"), required=True)
ap.add_argument("--groups", type=int, default=2)
ap.add_argument("--dirs", type=int, default=3)
a = ap.parse_args()
tree = Path(a.tree).expanduser()
for sub in ("src", "bench", "tools"):
    sys.path.insert(0, str(tree / sub))
import mlx.core as mx  # noqa: E402
mx.set_cache_limit(8 << 30)
import r0_train as R0  # noqa: E402
import r0b_objective as OB  # noqa: E402
from exl3_mlx import block  # noqa: E402
from exl3_mlx import stqtrain as T  # noqa: E402
from exl3_mlx.precision import require_tier_a  # noqa: E402
from exl3_mlx.stqtrain import LOG2 as OB_LOG2, LOG08 as OB_LOG08  # noqa: E402

tier = require_tier_a()
model = T.Model(a.pack)
idx = T.index_entries(*a.entries.split(","))
groups = R0.load_groups(a.data, idx, 6144, None)
lora = T.tensors_to_lora(T.load_tensors(Path(a.adapter) / "adapter.safetensors"), model.layers, block.SITES)
scale = 2.0


def ref_of(r):
    return np.load(Path(a.ref_dir) / f"{R0.row_id(r)}.npy")


# --- 8(b): per-row dbar_code at the r0-main-2 export (one row per role / class, plus more)
dl = {(x["i"]): x for x in json.loads(Path(a.delivery).read_text())["rows"]}
picked, seen = [], set()
for g in groups:
    for r in g:
        cls = "pos" if r["role"] == "pos" else r["neg_class"]
        if cls not in seen or len(picked) < 6:
            picked.append(r)
            seen.add(cls)
    if len(seen) == 3 and len(picked) >= 6:
        break
b8 = []
for r in picked:
    c = OB.code_c(model.logprob(r, lora, scale), ref_of(r), r["code_span"])
    want = dl[r["i"]]["dbar_code"]
    b8.append({"i": r["i"], "class": "pos" if r["role"] == "pos" else r["neg_class"], "c": c, "dbar_code": want,
               "bitwise": c == want})
print(json.dumps({"8b": b8}), flush=True)

# --- FD of the written loss through the coupled path, on the N smallest groups
small = sorted(groups, key=lambda g: sum(len(r["input_ids"]) for r in g))[:a.groups]
ref = {R0.row_id(r): ref_of(r) for g in small for r in g}


class A:
    ipo_tau, ipo_anchor_lambda, rows_per_pass = 0.05, 1.0, 2


acc, toks, info, stop = R0.ipo_step_grads(model, small, lora, scale, ref, A(), {})
assert stop is None, stop
cs = {R0.row_id(r): OB.code_c(model.logprob(r, lora, scale), ref[R0.row_id(r)], r["code_span"]) for g in small for r in g}


def loss_at(lo):
    tot = 0.0
    for g in small:
        c = [OB.code_c(model.logprob(r, lo, scale), ref[R0.row_id(r)], r["code_span"]) for r in g]
        tot += sum(((c[0] - x) - 0.05) ** 2 for x in c[1:]) / (len(g) - 1) + max(0.0, -c[0])
    return tot


P = T.lora_to_tensors(lora)
keys = [k for k in sorted(P) if k.endswith("lora_b")]
gr = np.random.default_rng(1031)
fd_rows = []
for di in range(a.dirs):
    d = {k: gr.standard_normal(P[k].shape).astype(np.float32) for k in keys}
    nrm = np.sqrt(sum(float(np.sum(d[k].astype(np.float64) ** 2)) for k in keys))
    d = {k: (d[k] / nrm).astype(np.float32) for k in keys}
    an = sum(float(np.sum(acc[k].astype(np.float64) * d[k])) for k in keys)
    rec = {"dir": di, "analytic": an}
    for eps in (3e-3, 1e-2):
        up = T.tensors_to_lora({k: (P[k] + eps * d[k] if k in d else P[k]) for k in P}, model.layers, block.SITES)
        dn = T.tensors_to_lora({k: (P[k] - eps * d[k] if k in d else P[k]) for k in P}, model.layers, block.SITES)
        fd = (loss_at(up) - loss_at(dn)) / (2 * eps)
        rec[f"fd_{eps}"] = fd
        rec[f"rel_{eps}"] = abs(an - fd) / max(abs(fd), 1e-12)
    fd_rows.append(rec)
    print(json.dumps(rec), flush=True)
# --- the pre-registered NOISE BASELINE: the same-point GAW-objective FD (same forward/backward machinery, the GAW
# cotangent w*m/C frozen at this point, i.e. the surrogate the trainer differentiates), same directions and epsilons
rows_s = [r for g in small for r in g]
cot = {}
for r in rows_s:
    d0 = model.logprob(r, lora, scale).astype(np.float64) - ref[R0.row_id(r)].astype(np.float64)
    m = (d0 < OB_LOG2) if r["weight"] > 0 else (d0 > OB_LOG08)
    cot[R0.row_id(r)] = (np.float32(r["weight"]) * m.astype(np.float32) / np.float32(T.C_GAW)).astype(np.float32)
gacc = None
for b0 in range(0, len(rows_s), 2):
    sub = rows_s[b0:b0 + 2]
    fns = [(lambda cc: (lambda nll: cc))(cot[R0.row_id(r)]) for r in sub]
    for grads, _ in model.rows_grads(sub, lora, scale, fns):
        g_ = T.lora_to_tensors(grads)
        gacc = g_ if gacc is None else {k: (gacc[k] + g_[k]).astype(np.float32) for k in gacc}


def gaw_surrogate(lo):
    return float(sum(-np.sum(cot[R0.row_id(r)].astype(np.float64) * model.logprob(r, lo, scale).astype(np.float64))
                     for r in rows_s))


gr = np.random.default_rng(1031)  # the SAME directions as the 0b FD
gaw_rows = []
for di in range(a.dirs):
    d = {k: gr.standard_normal(P[k].shape).astype(np.float32) for k in keys}
    nrm = np.sqrt(sum(float(np.sum(d[k].astype(np.float64) ** 2)) for k in keys))
    d = {k: (d[k] / nrm).astype(np.float32) for k in keys}
    an = sum(float(np.sum(gacc[k].astype(np.float64) * d[k])) for k in keys)
    rec = {"dir": di, "analytic": an}
    for eps in (3e-3, 1e-2):
        up = T.tensors_to_lora({k: (P[k] + eps * d[k] if k in d else P[k]) for k in P}, model.layers, block.SITES)
        dn = T.tensors_to_lora({k: (P[k] - eps * d[k] if k in d else P[k]) for k in P}, model.layers, block.SITES)
        fd = (gaw_surrogate(up) - gaw_surrogate(dn)) / (2 * eps)
        rec[f"fd_{eps}"] = fd
        rec[f"rel_{eps}"] = abs(an - fd) / max(abs(fd), 1e-12)
    gaw_rows.append(rec)
    print(json.dumps({"gaw_baseline": rec}), flush=True)


def verdict(ipo, gaw):
    """Pre-registered (round-0 agent, PLAN v3.1 6.2 #11): at the better eps, median rel err over the directions <=
    max(1e-3, 2 x the GAW baseline median at that eps) AND every directional-derivative sign agrees."""
    best = None
    for eps in (3e-3, 1e-2):
        med = float(np.median([x[f"rel_{eps}"] for x in ipo]))
        gmed = float(np.median([x[f"rel_{eps}"] for x in gaw]))
        if best is None or med < best["median_rel"]:
            best = {"eps": eps, "median_rel": med, "gaw_median_rel": gmed, "bar": max(1e-3, 2 * gmed)}
    signs = all(np.sign(x["analytic"]) == np.sign(x[f"fd_{best['eps']}"]) for x in ipo)
    best["signs_agree"] = bool(signs)
    best["PASS"] = bool(best["median_rel"] <= best["bar"] and signs)
    return best


fd_verdict = verdict(fd_rows, gaw_rows)
print(json.dumps({"fd_verdict": fd_verdict}), flush=True)
res = {"tier": tier, "coupled_rows": info["coupled"], "c": cs, "8b": b8, "8b_PASS": bool(len(b8) >= 6 and all(
       x["bitwise"] for x in b8) and {x["class"] for x in b8} >= {"pos", "incorrect", "compile_error"}),
       "fd": fd_rows, "gaw_baseline": gaw_rows, "fd_verdict": fd_verdict,
       "groups": [[r["i"] for r in g] for g in small]}
Path(a.out).write_text(json.dumps(res, indent=1))
