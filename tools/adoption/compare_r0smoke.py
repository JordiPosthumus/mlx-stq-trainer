"""F1 cross-chip TRAINING identity: bitwise compare of two r0_train smoke run dirs (same rows, same init).
After each saved step: every LoRA tensor (adapter.safetensors), Adam m and v per tensor (optimizer.safetensors), adam_t;
per-row reference logpi at init (ref/*.npy, per token); per-step logged loss terms; val metrics.
  python compare_r0smoke.py <run A> <run B>   -> JSON report on stdout; exit 0 iff identical AND both runs hold
  step-000001 and step-000002 complete; exit 2 = incomplete; exit 1 = a difference"""
import json
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

def _crash(t, v, tb):  # any crash is "no verdict" (3), never confused with a difference (1)
    sys.__excepthook__(t, v, tb)
    sys.exit(3)


sys.excepthook = _crash
A, B = Path(sys.argv[1]), Path(sys.argv[2])
rep = {"a": str(A), "b": str(B), "identical": True, "first_diff": None, "checks": {}}


def diff(name, x, y):
    if x.shape != y.shape or x.dtype != y.dtype:
        return {"what": name, "shape": [list(x.shape), list(y.shape)], "dtype": [str(x.dtype), str(y.dtype)]}
    if x.tobytes() == y.tobytes():
        return None
    d = np.abs(x.astype(np.float64) - y.astype(np.float64))
    return {"what": name, "max_abs": float(d.max()), "n_diff": int((x != y).sum()), "n": int(x.size)}


def record(group, bad, n):
    rep["checks"][group] = {"compared": n, "differing": len(bad), "first": bad[0] if bad else None}
    if bad:
        rep["identical"] = False
        rep["first_diff"] = rep["first_diff"] or bad[0]


ja = json.loads((A / "run.json").read_text())
jb = json.loads((B / "run.json").read_text())
rep["init_sha256"] = [ja["init_sha256"], jb["init_sha256"]]
rep["hosts"] = [(ja["env"].get("device") or {}).get("device_name"), (jb["env"].get("device") or {}).get("device_name")]
if ja["init_sha256"] != jb["init_sha256"]:
    record("init", [{"what": "init_sha256"}], 1)

ra = sorted(p.name for p in (A / "ref").glob("*.npy"))
rb = sorted(p.name for p in (B / "ref").glob("*.npy"))
bad = [{"what": "ref row sets differ"}] if ra != rb else []
for n in ra if not bad else []:
    d = diff(f"ref/{n}", np.load(A / "ref" / n), np.load(B / "ref" / n))
    if d:
        bad.append(d)
record("ref_logpi_per_row", bad, len(ra))

REQUIRED = ["step-000001", "step-000002"]  # F1 spec: >= 2 Adam steps, every step compared
sa_ = sorted(p.name for p in (A / "ckpt").iterdir()) if (A / "ckpt").is_dir() else []
sb_ = sorted(p.name for p in (B / "ckpt").iterdir()) if (B / "ckpt").is_dir() else []
missing = [f"{x}/{s_}" for x, have in (("A", sa_), ("B", sb_)) for s_ in REQUIRED
           if s_ not in have or not all((Path(sys.argv[1 if x == "A" else 2]) / "ckpt" / s_ / f).is_file()
                                        for f in ("adapter/adapter.safetensors", "optimizer.safetensors", "state.json"))]
if missing or sa_ != sb_:
    rep["identical"] = False
    rep["incomplete"] = {"missing": missing, "steps_a": sa_, "steps_b": sb_}
    print(json.dumps(rep, indent=1))
    sys.exit(2)  # INCOMPLETE is never IDENTICAL
steps = REQUIRED
for s in steps:
    for f in ("adapter/adapter.safetensors", "optimizer.safetensors"):
        ta, tb = load_file(str(A / "ckpt" / s / f)), load_file(str(B / "ckpt" / s / f))
        bad = [{"what": f"{s}/{f}: key sets differ"}] if sorted(ta) != sorted(tb) else []
        for k in sorted(ta) if not bad else []:
            d = diff(f"{s}/{f}:{k}", ta[k], tb[k])
            if d:
                bad.append(d)
        record(f"{s}/{f}", bad, len(ta))
    sa = json.loads((A / "ckpt" / s / "state.json").read_text())
    sb = json.loads((B / "ckpt" / s / "state.json").read_text())
    record(f"{s}/adam_t", [] if sa["adam_t"] == sb["adam_t"] else [{"what": f"{s} adam_t", "a": sa["adam_t"],
                                                                     "b": sb["adam_t"]}], 1)

KEYS = ("loss", "term_pos", "term_neg", "term_anchor", "grad_norm", "clip_scale", "tokens", "train_pos_dbar_preupdate",
        "sat_pos", "sat_neg", "neg_rows_hinged_off", "pos_rows_anchor_active", "route_flips_recompute")


def events(d, kind):
    return [json.loads(x) for x in (d / "log.jsonl").read_text().splitlines() if json.loads(x)["event"] == kind]


for kind, keys in (("step", KEYS), ("eval", ("val_acc", "val_margin", "val_pos_lbar", "val_pairs"))):
    ea, eb = events(A, kind), events(B, kind)
    bad = [] if len(ea) == len(eb) else [{"what": f"{kind} count {len(ea)} vs {len(eb)}"}]
    for x, y in zip(ea, eb):
        for k in keys:
            if x.get(k) != y.get(k):
                bad.append({"what": f"{kind} step {x.get('step')} {k}", "a": x.get(k), "b": y.get(k)})
    record(f"log_{kind}", bad, len(ea))
print(json.dumps(rep, indent=1))
sys.exit(0 if rep["identical"] else 1)
