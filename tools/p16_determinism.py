"""P1.6 determinism on a REAL prefix entry: the full suffix step (layers 36-39 forward, exact head, manual low-mem
backward) run R times; every LoRA gradient must be bitwise identical across runs, and the backward's recompute must
reproduce the forward's routing (route_flips_recompute == 0). --scatter atomic repeats it with the old float-atomic
window scatter (the before picture).
  python tools/p16_determinism.py --pack <pack> --entries <dir of entry dirs> --adapter <adapter.safetensors>
         --length 3000 --runs 3 --scatter band --out <json>"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

TREE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TREE / "src"))
sys.path.insert(0, str(TREE / "bench"))
import benchlib  # noqa: E402
from exl3_mlx import block, stq  # noqa: E402
from exl3_mlx.block import Layer, LayerWeights  # noqa: E402
from exl3_mlx.precision import require_tier_a  # noqa: E402
from exl3_mlx.suffix import head_dense, row_head  # noqa: E402

LAYERS = (36, 37, 38, 39)


def main():
    ap = argparse.ArgumentParser()
    for k in ("pack", "entries", "adapter", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--length", type=int, default=3000)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--scatter", choices=("band", "atomic"), default="band")
    a = ap.parse_args()
    tier = require_tier_a()
    env = benchlib.environment(TREE)
    pack = Path(a.pack)
    cfg = json.loads((pack / "config.json").read_text())["text_config"]
    trunk = stq.quant_from_config(str(pack / "config.json"), "trunk_quant")
    expert = stq.quant_from_config(str(pack / "config.json"), "expert_quant")
    cands = []
    for d in sorted(Path(a.entries).iterdir()):
        if (d / "entry.json").exists():
            meta = json.loads((d / "entry.json").read_text())
            n_tok = meta["key"]["shape"][1]
            if n_tok >= a.length + 1:
                cands.append((n_tok, d))
    if not cands:
        raise SystemExit(f"no entry with >= {a.length + 1} tokens")
    n_tok, d = min(cands)
    meta = json.loads((d / "entry.json").read_text())
    ids = np.frombuffer(bytes.fromhex(meta["key"]["tokens_hex"]), dtype="<i8")[:a.length + 1].tolist()
    st = mx.load(str(d / "state.safetensors"))
    n = a.length
    h, pre = st["h"][0, :n], st["pre"][0, :n].astype(mx.float32)
    base_state = {"shared_kv": [st["kv0"][0, :n]], "index_keys": [st["kv1"][0, :n]], "candidates": [st["kv3"][0, :n]]}
    weights = {L: LayerWeights(str(pack), L, cfg, trunk, expert) for L in LAYERS}
    head = head_dense(str(pack / "model-globals.safetensors"), trunk)
    norm_w = stq.read_tensor(str(pack / "model-globals.safetensors"), "norm.weight")
    ad = mx.load(a.adapter)
    lora = {L: tuple(ad[f"blocks.{L}.attn.linears.{s_}.lora_{p_}"].astype(mx.float32)
                     for s_ in ("wq_a", "wo_b") for p_ in ("a", "b")) for L in LAYERS}
    loss_start = n // 2
    runs = []
    for i in range(a.runs):
        block.STATS["route_flips_recompute"] = 0
        t0 = time.perf_counter()
        state = dict(base_state, selected=[mx.zeros((n, 0), dtype=mx.int32)])
        hs, pres, saved = [h], [pre], {}
        for L in LAYERS:
            layer = Layer(weights[L], 2.0, deterministic=(a.scatter == "band"))
            outs, nxt, store = layer.forward(hs, pres, lora[L], state)
            saved[L] = (hs, pres, store, layer)
            hs, pres = outs, nxt
        nll, n_sup, dh, dpre = row_head(hs[0], pres[0], norm_w, cfg["rms_norm_eps"], ids, loss_start, head)
        d_out, d_pre, grads = [dh], [dpre], {}
        for L in reversed(LAYERS):
            lh, lp, store, layer = saved[L]
            d_out, d_pre, g = layer.backward(lh, lp, lora[L], state, store, d_out, d_pre)
            for (s_, p_), gv in zip([(s_, p_) for s_ in ("wq_a", "wo_b") for p_ in ("a", "b")], g):
                grads[f"{L}.{s_}.{p_}"] = np.array(gv)
        sel = np.array(state["selected"][0])
        runs.append({"t_s": time.perf_counter() - t0, "nll_sum": nll, "route_flips_recompute":
                     block.STATS["route_flips_recompute"], "selected_sha": hashlib.sha256(sel.tobytes()).hexdigest(),
                     "grad_sha": {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in grads.items()},
                     "_grads": grads})
        print(json.dumps({k: v for k, v in runs[-1].items() if k not in ("_grads", "grad_sha")}), flush=True)
    g0 = runs[0]["_grads"]
    cmp = {}
    for k in g0:
        diffs = [float(np.abs(r["_grads"][k].astype(np.float64) - g0[k]).max() / (np.abs(g0[k]).max() + 1e-30))
                 for r in runs[1:]]
        cmp[k] = {"bitwise_all_runs": all(r["grad_sha"][k] == runs[0]["grad_sha"][k] for r in runs[1:]),
                  "max_rel_diff_vs_run0": max(diffs) if diffs else 0.0}
    res = {"entry": d.name[:16], "length": n, "loss_start": loss_start, "scatter": a.scatter, "tier": tier,
           "runs": [{k: v for k, v in r.items() if k != "_grads"} for r in runs], "compare": cmp,
           "all_bitwise": all(c["bitwise_all_runs"] for c in cmp.values()),
           "nll_identical": len({r["nll_sum"] for r in runs}) == 1,
           "selected_identical": len({r["selected_sha"] for r in runs}) == 1,
           "route_flips_recompute_total": sum(r["route_flips_recompute"] for r in runs)}
    print(json.dumps({k: res[k] for k in ("scatter", "all_bitwise", "nll_identical", "selected_identical",
                                          "route_flips_recompute_total")}), flush=True)
    print(benchlib.write(Path(a.out), env, res))


if __name__ == "__main__":
    main()
