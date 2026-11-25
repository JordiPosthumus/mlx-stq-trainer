#!/usr/bin/env python3
"""Real-pack GPU gate for B20 + loop (docs/LOOP_B20.md section 4): run once on the host before a loop arm launches.

On N real boundary-20 entries (cut to --tokens positions; a causal prefix of an entry is the entry of that prefix):
  G1  LoopModel at T = 1 == the B20 Model chain, log-probs bit for bit;
  G2  T = passes at init (entry gates 0) == the B20 chain, log-probs bit for bit (any LoRA; B ~ N(0, 1e-3) here);
  G3  tied T = passes at init: rows_grads LoRA grads (incl. comp_wkv with --comp-wkv) == B20 rows_grads bit for bit,
      the entry-gate grads finite and non-zero (the gate learns from step 0);
  G4  open gates (gs = 0.05): log-probs change and stay finite;
  T   wall time and peak MLX memory of one B20 rows_grads vs one looped rows_grads on the same rows (the numbers the
      run plan needs; same process, B20 first).
Writes <out>.json and exits 1 on any failed check.

  MLX_METAL_GPU_ARCH=applegpu_g16s tools/with_gpu_lock.sh loop-gate -- python tools/loop_gate.py \
      --pack <pack view> --entries <b20 cache root[,root]> --core 28-35 --passes 2 --comp-wkv --out runs/loop-gate
"""
import argparse
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

TREE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TREE / "src"))
from exl3_mlx import block  # noqa: E402
from exl3_mlx import loop as LP  # noqa: E402
from exl3_mlx import stqtrain as T  # noqa: E402

EOS = 1


def rows_from_entries(roots, n_rows, tokens):
    idx = T.index_entries(*roots)
    picked = []
    for key in sorted(idx):
        ids = np.frombuffer(bytes.fromhex(key), dtype="<i8").astype(np.int64).tolist()
        if len(ids) < 64:
            continue
        n = min(len(ids), tokens)
        input_ids = ids[:n + 1] if n < len(ids) else ids + [EOS]
        picked.append({"entry": idx[key], "input_ids": input_ids, "loss_start": max(1, n - 255), "i": len(picked)})
        if len(picked) == n_rows:
            break
    if len(picked) < n_rows:
        raise SystemExit(f"only {len(picked)} usable entries under {roots}")
    return picked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--entries", required=True)
    ap.add_argument("--core", default="28-35")
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--lora-mode", choices=("tied", "separate"), default="tied")
    ap.add_argument("--rows", type=int, default=2)
    ap.add_argument("--tokens", type=int, default=2048)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--comp-wkv", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.core.split("-"))
    spec = LP.LoopSpec(lo, hi + 1, passes=a.passes, lora_mode=a.lora_mode)
    t0 = time.perf_counter()
    m = LP.LoopModel(a.pack, spec, layers=range(21, 40), boundary=20, frozen_spec_layers=(20,))
    rep = {"spec": spec.to_json(), "t_load_s": time.perf_counter() - t0, "checks": {}}
    rows = rows_from_entries([Path(r) for r in a.entries.split(",")], a.rows, a.tokens)
    rep["rows"] = [{"entry": str(r["entry"]), "tokens": len(r["input_ids"]) - 1} for r in rows]
    sites = tuple(block.SITES)
    lora = T.init_lora(m.weights, m.layers, sites, a.rank, 1031)
    if a.comp_wkv:
        lora = T.init_comp_lora(lora, m.spec_weights[m.spec_kv_source], m.spec_kv_source, a.rank, 1031)
    g = np.random.default_rng(7)
    lora = {L: {s: (ab[0], mx.array((1e-3 * g.standard_normal(ab[1].shape)).astype(np.float32)))
                for s, ab in d.items()} for L, d in lora.items()}
    scale = 2.0
    fns = [lambda nll, n=len(r["input_ids"]) - r["loss_start"]: np.full(nll.shape, np.float32(1.0 / n), np.float32)
           for r in rows]
    ok = True

    def check(name, passed, **info):
        nonlocal ok
        ok &= bool(passed)
        rep["checks"][name] = dict(info, passed=bool(passed))
        print(json.dumps({name: rep["checks"][name]}), flush=True)

    same = lambda x, y: all(np.array_equal(np.asarray(p), np.asarray(q)) for p, q in zip(x, y))  # noqa: E731
    base = T.Model.logprobs_batched(m, rows, lora, scale)
    m.passes = 1
    check("G1_T1_is_B20", same(m.logprobs_batched(rows, lora, scale), base))
    m.passes = spec.passes
    loop = LP.init_loop(spec, lora, m.cfg["hidden_size"], m.cfg["hc_mult"])
    m.set_loop(loop)
    check("G2_loop_at_init_is_B20", same(m.logprobs_batched(rows, lora, scale), base))

    mx.reset_peak_memory()
    t1 = time.perf_counter()
    want = T.Model.rows_grads(m, rows, lora, scale, fns)
    rep["timing"] = {"b20_rows_grads_s": time.perf_counter() - t1, "b20_peak_gib": mx.get_peak_memory() / 2**30}
    mx.reset_peak_memory()
    t1 = time.perf_counter()
    got = m.rows_grads(rows, lora, scale, fns)
    rep["timing"].update(loop_rows_grads_s=time.perf_counter() - t1, loop_peak_gib=mx.get_peak_memory() / 2**30)
    rep["timing"]["ratio"] = rep["timing"]["loop_rows_grads_s"] / rep["timing"]["b20_rows_grads_s"]
    print(json.dumps({"timing": rep["timing"]}), flush=True)
    if spec.lora_mode == "tied":
        diffs = []
        for (g1, _), (g2, _) in zip(got, want):
            t1_, t2_ = T.lora_to_tensors(g1), T.lora_to_tensors(g2)
            diffs += [k for k in t2_ if k not in t1_ or not np.array_equal(t1_[k], t2_[k])]
        check("G3_tied_grads_are_B20", not diffs, differing=diffs[:8])
    lg = got[0][1]["loop_grads"]
    gs = [k for k in lg if k.endswith(".gs")]
    check("G3_entry_grads", all(np.isfinite(v).all() for v in lg.values()) and all(np.abs(lg[k]).max() > 0 for k in gs),
          gs_absmax={k: float(np.abs(lg[k]).max()) for k in gs})
    opened = LP.init_loop(spec, lora, m.cfg["hidden_size"], m.cfg["hc_mult"])
    for e in opened["entry"].values():
        e["gs"] = mx.full(e["gs"].shape, 0.05, dtype=mx.float32)
    m.set_loop(opened)
    lp = m.logprobs_batched(rows, lora, scale)
    delta = max(float(np.abs(np.asarray(x) - np.asarray(y)).max()) for x, y in zip(lp, base))
    check("G4_open_gates_move_and_stay_finite", delta > 0 and all(np.isfinite(np.asarray(x)).all() for x in lp),
          max_abs_dlogp=delta)
    rep["ok"] = ok
    Path(a.out).with_suffix(".json").write_text(json.dumps(rep, indent=1, default=str))
    print("LOOP GATE", "PASS" if ok else "FAIL", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
