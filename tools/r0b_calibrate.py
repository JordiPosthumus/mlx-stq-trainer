"""Round-0b known-null calibration (PLAN_ROUND0B_v3.1 3.4): the held-out rule on r0-main-2, which delivered no code
contrast. With the 0b pin's OWN forward (Model.logprob, the dcdd272 src) and aggregator / sign-flip module:
  1. the step-0 val reference: per-token val log-probs at B = 0 from r0-main-init (dcdd272 never saved them);
  2. for each checkpoint (r0-main-2 step-000017, step-000034): val log-probs at its adapter, the code-span D_val / P_val /
     D_val_incorrect / f+_val / D_val strata on the twin-free-12 clean pairs, the exact sign-flip p_val, UB and SE, and
     the all-15 versions; U-memorise reachability (SE < 0.00367).
Pre-registered consequence (3.4): p_val <= 0.10 at EITHER checkpoint -> the held-out rule does not discriminate; 0b is
not launched until it is re-specified.
  MLX_METAL_GPU_ARCH=applegpu_g16s python tools/r0b_calibrate.py --pack <pack-subset> --entries <root> --val <val rows>
      --val-guard-tasks <twin-free file> --init <r0-main-init> --ckpt <dir>[,<dir>] --rank 64 --alpha 128 --out <json>"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

TREE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TREE / "src"))
sys.path.insert(0, str(TREE / "bench"))
sys.path.insert(0, str(TREE / "tools"))
import benchlib  # noqa: E402
import r0_train as R0  # noqa: E402
import r0b_objective as OB  # noqa: E402
from exl3_mlx import block  # noqa: E402
from exl3_mlx import stqtrain as T  # noqa: E402
from exl3_mlx.precision import require_tier_a  # noqa: E402

SE_MEMORISE = 0.00367  # U-memorise needs UB < 0.005 at D_val <= 0: reachable only if t.90,11 * SE < 0.005


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("pack", "entries", "val", "val_guard_tasks", "init", "ckpt", "out"):
        ap.add_argument("--" + k.replace("_", "-"), required=True)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--alpha", type=float, default=128.0)
    ap.add_argument("--mlx-cache-limit-gb", type=int, default=8)
    ap.add_argument("--sites", default=None, help="comma list (default: every block site, as r0-main-2 trained)")
    a = ap.parse_args(argv)
    import mlx.core as mx
    mx.set_cache_limit(int(a.mlx_cache_limit_gb) << 30)
    tier = require_tier_a()
    t0 = time.perf_counter()
    model = T.Model(a.pack)
    idx = T.index_entries(*a.entries.split(","))
    val_groups = R0.load_groups(a.val, idx, 6144, None, val=True)
    guard = set(R0.load_val_guard(a.val_guard_tasks, val_groups)["tasks"])
    rows = [r for g in val_groups for r in g]
    sites = tuple(x for x in block.SITES if a.sites is None or x in a.sites.split(","))
    scale = a.alpha / a.rank

    def lora_of(path):
        return T.tensors_to_lora(T.load_tensors(path), model.layers, sites)
    init = lora_of(a.init)
    if any(np.any(v) for k, v in T.lora_to_tensors(init).items() if k.endswith("lora_b")):
        raise SystemExit("--init has nonzero LoRA B: the step-0 reference must be the base (B = 0)")
    ref = {R0.row_id(r): np.asarray(model.logprob(r, init, scale), np.float32) for r in rows}  # step-0 val reference
    res = {"env": benchlib.environment(TREE), "tier": tier, "init_sha256": T.file_sha256(a.init),
           "val_guard_sha256": T.file_sha256(a.val_guard_tasks), "rows": len(rows), "ckpts": {}}
    for ck in a.ckpt.split(","):
        adapter = Path(ck) / "adapter" / "adapter.safetensors"
        lp = {R0.row_id(r): model.logprob(r, lora_of(adapter), scale) for r in rows}
        vrows = R0._code_rows(rows, lp, ref)
        tf, al = OB.val_aggregate(vrows, guard), OB.val_aggregate(vrows, None)
        res["ckpts"][str(ck)] = {
            "adapter_sha256": T.file_sha256(adapter), "twinfree": tf, "all": al,
            "u_memorise_reachable": bool(tf["SE"] == tf["SE"] and tf["SE"] < SE_MEMORISE),
            "rule_discriminates": bool(tf["p_val"] > 0.10),
            "per_row": [{k: v for k, v in r.items()} for r in vrows]}
        print(json.dumps({"ckpt": str(ck), "D_val": tf["D_val"], "p_val": tf["p_val"], "UB": tf["UB"], "SE": tf["SE"],
                          "P_val": tf["P_val"], "D_val_incorrect": tf["D_val_incorrect"], "f_plus_val": tf["f_plus_val"],
                          "tasks": tf["tasks"], "pairs": tf["pairs"]}), flush=True)
    res["stops_0b"] = any(not c["rule_discriminates"] for c in res["ckpts"].values())
    res["t_s"] = time.perf_counter() - t0
    Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({"stops_0b (p_val <= 0.10 at either ckpt)": res["stops_0b"]}), flush=True)


if __name__ == "__main__":
    main()
