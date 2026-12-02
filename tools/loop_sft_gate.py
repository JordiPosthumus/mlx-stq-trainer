#!/usr/bin/env python3
"""Real-pack gate for the looped-Qwen-layout SFT (docs/LOOP_SFT.md section 4). On N rows of a loop_data_build set
whose boundary-20 entries are cached:
  S1  stem T = 1, 2, 3 at init == the stock chain (no adapter), log-probs bit for bit;
  S2  the teacher (s_0 through the frozen coda) == the stock final state, bit for bit, with opened loop parameters;
  S3  one real SFT step (CE + KL anchor): finite loss and grads, loop keys only, a non-zero entry-gate gradient.
Writes <out>.json; exits 1 on a failure. Timing belongs to `loop_sft_train.py --time-steps 10`.

  MLX_METAL_GPU_ARCH=applegpu_g16s tools/with_gpu_lock.sh loop-sft-gate -- python tools/loop_sft_gate.py \
      --pack <view> --entries <roots> --rows loopdata/rows.jsonl --core 24-31 --out runs/loop-sft-gate
"""
import argparse
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

TREE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TREE / "src"))
sys.path.insert(0, str(TREE / "tools"))
from exl3_mlx import loop as LP  # noqa: E402
from exl3_mlx import loop_sft as S  # noqa: E402
from exl3_mlx import stqtrain as T  # noqa: E402
from loop_sft_train import THINK_END_ID, load_rows, parse_targets  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--entries", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--core", default="24-31")
    ap.add_argument("--targets", default="all")
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--entry-rank", type=int, default=64)
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sites = parse_targets(a.targets)
    lo, hi = (int(x) for x in a.core.split("-"))
    spec = LP.LoopSpec(lo, hi + 1, passes=3, lora_mode="stem", lora_rank=a.lora_rank, entry_rank=a.entry_rank)
    m = LP.LoopModel(a.pack, spec, layers=range(21, 40), boundary=20, frozen_spec_layers=(20,))
    m.stop_id = THINK_END_ID
    rows, missing = load_rows([a.rows], T.index_entries(*[Path(r) for r in a.entries.split(",")]))
    rows = [r for r in rows if r.get("kind", "sup") == "sup"][:a.n]
    if len(rows) < a.n:
        raise SystemExit(f"only {len(rows)} rows with cached entries ({missing} missing)")
    none = {L: {} for L in m.layers}
    rep, ok = {"spec": spec.to_json(), "sites": list(sites), "rows": [len(r["input_ids"]) - 1 for r in rows], "checks": {}}, True

    def check(name, passed, **info):
        nonlocal ok
        ok &= bool(passed)
        rep["checks"][name] = dict(info, passed=bool(passed))
        print(json.dumps({name: rep["checks"][name]}, default=float), flush=True)

    same = lambda x, y: all(np.array_equal(np.asarray(p), np.asarray(q)) for p, q in zip(x, y))  # noqa: E731
    stock = T.Model.logprobs_batched(m, rows, none, 2.0)
    m.set_loop(m.new_loop(sites=sites))
    for t in (1, 2, 3):
        m.passes = t
        check(f"S1_T{t}_at_init_is_stock", same(m.logprobs_batched(rows, none, 2.0), stock))
    g = np.random.default_rng(0)
    opened = m.new_loop(sites=sites)
    for e in opened["entry"].values():
        e["gs"] = mx.full(e["gs"].shape, 0.05, dtype=mx.float32)
    for part in ("core_lora", "coda_lora"):
        for L, d in opened[part].items():
            opened[part][L] = {s: (x, mx.array((1e-3 * g.standard_normal(y.shape)).astype(np.float32)))
                               for s, (x, y) in d.items()}
    m.set_loop(opened)
    m.passes = 1
    sh, sp = m.final_states(rows, none, 2.0)
    m.passes = 2
    seen = {}

    def head_fn(i, h, pre, teacher):
        seen[i] = teacher
        return mx.zeros(h.shape, dtype=h.dtype), mx.zeros(pre.shape, dtype=pre.dtype), {}

    m.rows_grads_fn(rows, none, 2.0, head_fn, teacher=True)
    check("S2_teacher_is_stock", all(mx.array_equal(seen[i][0], sh[i]).item() and
                                     mx.array_equal(seen[i][1], sp[i]).item() for i in range(len(rows))))
    # S3: one real step from init. With every gate at 0, pass q's input is the anchor whatever pass q-1 produced, so at
    # depth T only the entry feeding the LAST pass (p{T-1}) can get a gate gradient; the earlier entries' gates must stay
    # exactly 0 (structural, not a bug). S3 takes the plan's own depth draw (T in {2, 3}), S3b forces T = 2 (p1).
    for name, mtp in (("S3_one_step", spec.passes), ("S3b_one_step_T2", 2)):
        m.set_loop(m.new_loop(sites=sites))
        cfg = S.SFTConfig(steps=1, rows_per_step=len(rows), rows_per_pass=len(rows), ret_frac=0.0, max_train_passes=mtp)
        tr = S.LoopSFT(m, rows, [], cfg, Path(a.out).parent, log=lambda r: None)
        rec = tr.train_step()
        t = rec["depths"][0]
        st = LP.entry_stats(m.loop)
        moved = st[f"p{t - 1}"]["gs_absmax"]
        still = {q: st[q]["gs_absmax"] for q in st if q != f"p{t - 1}"}
        check(name, np.isfinite(rec["grad_norm"]) and rec["ce"] is not None and np.isfinite(rec["ce"]) and moved > 0
              and all(v == 0 for v in still.values()), ce=rec["ce"], kl=rec["kl"], grad_norm=rec["grad_norm"],
              depth=t, gs_absmax_last_entry=moved, gs_absmax_other_entries=still, t_step_s=rec["t_step_s"],
              peak_gb=rec["peak_gb"])
    rep["ok"] = ok
    Path(a.out).with_suffix(".json").write_text(json.dumps(rep, indent=1, default=float))
    print("LOOP SFT GATE", "PASS" if ok else "FAIL", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
