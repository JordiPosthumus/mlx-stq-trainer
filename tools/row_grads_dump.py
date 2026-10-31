"""Per-row LoRA gradients at FIXED adapter weights, dumped one safetensors per row, for entry-set comparisons (prefix
producer quality test A). Objective: the row's mean-token NLL over its supervised span (spec SFT cotangent fp32(1/n));
the adapter is any exported adapter dir (e.g. the r0 smoke export, B != 0, so A and B grads are live) at its alpha/rank.
Every entry is receipt- and sha-checked; the entry set must be ONE producer + ONE binding (it is a measurement set).
  MLX_METAL_GPU_ARCH=applegpu_g16s tools/with_gpu_lock.sh grads -- python tools/row_grads_dump.py --pack <pack> \
      --entries <one entry set root> --producer <dsv41-cpu|mlx-stq|...> --data <rows.jsonl> [--select p000,p001,...] \
      --adapter <export dir> --out <dir>
Output: <out>/g_<row>.safetensors (fp32, adapter keys), <out>/manifest.json (adapter sha, entry receipts per row,
nll per row, regime)."""
import argparse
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
from exl3_mlx import block  # noqa: E402
from exl3_mlx import stqtrain as T  # noqa: E402
from exl3_mlx.precision import require_tier_a  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    for k in ("pack", "entries", "producer", "data", "adapter", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--select", default="", help="comma list of row tags (meta 'tag'/'task'/'id') or indices")
    a = ap.parse_args()
    tier = require_tier_a()
    env = benchlib.environment(TREE)
    rows_raw = [json.loads(l) for l in Path(a.data).read_text().splitlines() if l.strip()]
    mp = Path(str(a.data) + ".meta.json")
    meta = json.loads(mp.read_text()) if mp.exists() else [{} for _ in rows_raw]
    meta = meta["rows"] if isinstance(meta, dict) else meta
    want = [x for x in a.select.split(",") if x]
    idx = T.index_entries(a.entries)
    rows = []
    for i, (r, m) in enumerate(zip(rows_raw, meta)):
        tag = str(m.get("tag") or m.get("id") or m.get("task") or i)
        if want and tag not in want and str(i) not in want:
            continue
        key = T.tokens_hex(r["input_ids"][:-1])
        if key not in idx:
            raise SystemExit(f"row {i} ({tag}): no entry in {a.entries}")
        rows.append({"i": i, "tag": tag, "input_ids": r["input_ids"], "loss_start": int(r["loss_start"]),
                     "entry": idx[key]})
    receipt = T.verify_entries([r["entry"] for r in rows], a.producer)
    cfg = json.loads((Path(a.adapter) / "adapter_config.json").read_text())
    scale = cfg["alpha"] / cfg["rank"]
    sites = tuple(s for s in block.SITES if T.TARGET_OF[s] in cfg.get("targets", ["wq_a", "wo_b"]))
    model = T.Model(a.pack)
    lora = T.tensors_to_lora(T.load_tensors(Path(a.adapter) / "adapter.safetensors"), model.layers, sites)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    per = []
    for r in rows:
        n = len(r["input_ids"]) - r["loss_start"]
        t0 = time.perf_counter()
        grads, info = model.row_grads(r, lora, scale, T.sft_token_scale(n))
        g = T.lora_to_tensors(grads)
        T.save_tensors(g, out / f"g_{r['tag']}.safetensors")
        per.append({"row": r["i"], "tag": r["tag"], "tokens": n, "nll_mean": float(-np.mean(info["logp"])),
                    "entry": str(r["entry"]), "grad_norm": float(np.sqrt(sum(float(np.sum(v * v)) for v in g.values()))),
                    "route_flips_recompute": info["route_flips_recompute"], "seconds": time.perf_counter() - t0})
        print(json.dumps(per[-1]), flush=True)
    (out / "manifest.json").write_text(json.dumps({
        "adapter": str(Path(a.adapter).resolve()), "adapter_sha256": cfg["adapter_sha256"], "scale": scale,
        "objective": "mean-token NLL (spec SFT cotangent fp32(1/n))", "entries": {k: v for k, v in receipt.items()
                                                                                  if k != "per_entry"},
        "rows": per, "env": env, "tier": tier}, indent=1, default=str))


if __name__ == "__main__":
    main()
