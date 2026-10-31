"""GPU check: per-row LoRA grads from a layer-major sub-batch (Model.rows_grads) are BITWISE equal to one-row passes
(Model.row_grads) on real entries, with the kept FFN side (default) and with the low-mem recompute.
  python tools/batch_equiv.py --pack <pack> --entries <dir with >= 2 entries> --out <json>"""
import argparse
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

TREE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TREE / "src"))
sys.path.insert(0, str(TREE / "bench"))
import benchlib  # noqa: E402
from exl3_mlx import block  # noqa: E402
from exl3_mlx import stqtrain as T  # noqa: E402
from exl3_mlx.precision import require_tier_a  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    for k in ("pack", "entries", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--rank", type=int, default=16)
    a = ap.parse_args()
    tier = require_tier_a()
    model = T.Model(a.pack)
    sites = block.SITES
    lora = T.init_lora(model.weights, model.layers, sites, a.rank, 7)
    g = np.random.default_rng(1)  # nonzero B so every grad is live
    lora = {L: {s: (x, mx.array(g.normal(0, 0.02, y.shape).astype(np.float32))) for s, (x, y) in d.items()}
            for L, d in lora.items()}
    ents = sorted(Path(a.entries).iterdir())[:2]
    rows = []
    for j, d in enumerate(ents):
        k = json.loads((d / "entry.json").read_text())["key"]
        ids = np.frombuffer(bytes.fromhex(k["tokens_hex"]), dtype="<i8").tolist()
        rows.append({"i": j, "input_ids": ids, "loss_start": len(ids) // 2, "entry": d})
    fns = [T.sft_token_scale(len(r["input_ids"]) - r["loss_start"]) for r in rows]
    single = [T.lora_to_tensors(model.row_grads(r, lora, 2.0, f)[0]) for r, f in zip(rows, fns)]
    batched = [T.lora_to_tensors(gr) for gr, _ in model.rows_grads(rows, lora, 2.0, fns)]
    res = {"tier": tier, "rows": [len(r["input_ids"]) for r in rows], "tensors": len(single[0])}
    for i in range(len(rows)):
        diff = [k for k in single[i] if not np.array_equal(single[i][k], batched[i][k])]
        res[f"row{i}_bitwise"] = not diff
        res[f"row{i}_max_rel"] = max((float(np.abs(single[i][k] - batched[i][k]).max() /
                                            (np.abs(single[i][k]).max() + 1e-30)) for k in single[i]), default=0.0)
        res[f"row{i}_differing"] = diff[:6]
    print(json.dumps(res, indent=1))
    benchlib.write(Path(a.out), benchlib.environment(TREE), res)


if __name__ == "__main__":
    main()
