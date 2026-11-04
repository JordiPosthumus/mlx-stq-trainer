#!/usr/bin/env python3
"""B20 GPU smoke checks (a) and (c) of tools/b20_smoke.sh (M5, under the gpu-lock; NOT run on CPU hosts):
  (a) one held-out row's log-prob through layers 20..39 (layer 20 frozen spec forward, 21-39 with a fresh B = 0 init)
      and the step-0 reference check on 3 rows: the scale-0 pass and the B = 0 / scale alpha/rank pass must agree
      EXACTLY (every c_r == 0 and c_full == 0), with the per-row layer-20 state shapes, t and peak_gb logged;
  (c) parity of ddiff_probe.logprobs_batched (over Model.load_row) vs Model.logprob on 2 rows: max abs diff <= 1e-4.
Writes <out>/smoke_check.json; exit 1 on any failure.
  python tools/b20_smoke_check.py --pack <view> --entries <root[,root]> --heldout-data <round0.rows.jsonl> \
      --heldout-groups <groups.txt> --ddiff-probe <ddiff_probe.py> --out <dir> [--rows 3] [--batch 2]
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
sys.path.insert(0, str(TREE / "tools"))
import b20_r0_train as B  # noqa: E402
import r0_train as R0  # noqa: E402
import r0b_objective as OB  # noqa: E402
from exl3_mlx import block  # noqa: E402
from exl3_mlx import stqtrain as T  # noqa: E402
from exl3_mlx.precision import require_tier_a  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    for f in ("--pack", "--entries", "--heldout-data", "--heldout-groups", "--out"):
        ap.add_argument(f, required=True)
    ap.add_argument("--ddiff-probe", default=str(B.DDIFF_DEFAULT))
    ap.add_argument("--rows", type=int, default=3, help="rows for the step-0 reference check")
    ap.add_argument("--batch", type=int, default=2, help="rows for the batched parity check")
    ap.add_argument("--row-cap", type=int, default=8192)
    ap.add_argument("--mlx-cache-limit-gb", type=float, default=8)
    a = ap.parse_args()
    dd = B.load_ddiff(a.ddiff_probe)
    mx.set_cache_limit(int(a.mlx_cache_limit_gb) << 30)
    tier = require_tier_a()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"tier": tier, "chip": mx.device_info().get("device_name"), "ok": True, "checks": {}}

    def fail(name, msg):
        res["ok"] = False
        res["checks"][name] = {"ok": False, "why": msg}
        print(f"FAIL {name}: {msg}", flush=True)

    t0 = time.perf_counter()
    model = T.Model(a.pack, **B.model_spec())
    res["model"] = {"layers": list(model.layers), "boundary": model.boundary, "spec_layers": list(model.spec_layers),
                    "kv_ratio": model.kv_ratio, "t_load_s": time.perf_counter() - t0}
    idx = T.index_entries(*a.entries.split(","))
    work = out / "work"
    work.mkdir(exist_ok=True)
    sub = dd.subset_rows(a.heldout_data, a.heldout_groups, work)
    groups = R0.load_groups(sub, idx, a.row_cap, None)
    rows = [r for g in groups for r in g][:max(a.rows, a.batch)]
    for r in rows:
        T.entry_receipt(r["entry"], boundary=model.boundary)
    sites = tuple(s for s in block.SITES if s in B.PREREG["sites"].split(","))
    lora = T.init_lora(model.weights, model.layers, sites, B.PREREG["rank"], B.PREREG["seed"])
    scale = B.PREREG["alpha"] / B.PREREG["rank"]
    # (a) one row through 20..39 + the layer-20 state shapes
    r0 = rows[0]
    n = len(r0["input_ids"]) - 1
    t0 = time.perf_counter()
    h, pre, st = model.load_row(r0["entry"], n)
    t_spec = time.perf_counter() - t0
    shapes = {k: list(v[0].shape) for k, v in st.items()}
    res["checks"]["layer20_state"] = {"ok": True, "positions": n, "shapes": shapes, "t_spec_s": t_spec,
                                      "peak_gb": mx.get_peak_memory() / 1e9, "prof": dict(block.PROF)}
    c = model.cfg
    if shapes["shared_kv"] != [n, c["head_dim"]] or shapes["selected"][0] != n or shapes["candidates"][1] == 0:
        fail("layer20_state", f"unexpected state shapes {shapes}")
    del h, pre, st
    t0 = time.perf_counter()
    lp = model.logprob(r0, lora, scale)
    res["checks"]["one_row_logprob"] = {"ok": bool(np.isfinite(lp).all()), "row": r0["i"], "tokens": int(len(lp)),
                                        "mean_logp": float(np.mean(lp)), "t_s": time.perf_counter() - t0,
                                        "peak_gb": mx.get_peak_memory() / 1e9}
    if not np.isfinite(lp).all():
        fail("one_row_logprob", "non-finite log-probs")
    # (a) step-0 reference check on --rows rows: scale 0 vs (B = 0, scale alpha/rank) must be exactly equal
    bad, recs = [], []
    for r in rows[:a.rows]:
        t0 = time.perf_counter()
        ref = np.asarray(model.logprob(r, lora, 0.0), np.float64)
        got = np.asarray(model.logprob(r, lora, scale), np.float64)
        cc = OB.code_c(got, ref, r["code_span"])
        cf = float(np.mean(got - ref))
        recs.append({"row": r["i"], "c": cc, "c_full": cf, "max_abs": float(np.abs(got - ref).max()),
                     "t_two_passes_s": time.perf_counter() - t0})
        if cc != 0.0 or cf != 0.0:
            bad.append(r["i"])
    res["checks"]["step0_reference"] = {"ok": not bad, "rows": recs, "bad": bad, "peak_gb": mx.get_peak_memory() / 1e9}
    if bad:
        fail("step0_reference", f"c_r != 0 with B = 0 on rows {bad}")
    # (c) batched parity: ddiff_probe.logprobs_batched over Model.load_row vs Model.logprob
    chunk = rows[:a.batch]
    logs = []
    reader = B.Reader(dd, model, a.batch, logs.append)
    t0 = time.perf_counter()
    lps, mode = reader(chunk, lora, scale, "parity")
    worst = max(float(np.abs(np.asarray(model.logprob(r, lora, scale), np.float64)
                             - np.asarray(lps[R0.row_id(r)], np.float64)).max()) for r in chunk)
    res["checks"]["batched_parity"] = {"ok": worst <= B.PREREG["parity_tol"], "mode": mode, "rows": [r["i"] for r in chunk],
                                       "max_abs_diff_vs_single": worst, "reader_checks": reader.checks,
                                       "t_s": time.perf_counter() - t0, "peak_gb": mx.get_peak_memory() / 1e9}
    if worst > B.PREREG["parity_tol"]:
        fail("batched_parity", f"max abs diff {worst} > {B.PREREG['parity_tol']} (the trainer would fall back to single-row)")
    # the in-tree twin (Model.logprobs_batched) must agree with the probe's path bitwise (same code path)
    twin = model.logprobs_batched(chunk, lora, scale)
    tw = max(float(np.abs(np.asarray(t, np.float64) - np.asarray(lps[R0.row_id(r)], np.float64)).max())
             for r, t in zip(chunk, twin))
    res["checks"]["model_logprobs_batched_twin"] = {"ok": tw == 0.0, "max_abs_diff": tw}
    if tw != 0.0:
        fail("model_logprobs_batched_twin", f"Model.logprobs_batched differs from ddiff_probe.logprobs_batched by {tw}")
    res["stats"] = {k: v for k, v in block.STATS.items()}
    res["prof"] = dict(block.PROF)
    res["peak_gb"] = mx.get_peak_memory() / 1e9
    (out / "smoke_check.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k != "prof"}, indent=1, default=float))
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
