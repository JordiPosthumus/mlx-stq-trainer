"""Routes-only full-depth routing dump on the 3090 (coordinator 2026-11-01): the dsv41-wide CUDA prefix producer
(dsv41.prefix_stq.StqPrefixProducer, device cuda, the dsv41-cuda numerics) over layers 0..35 of the STQ pack for the
20-row sample, recording every layer's router decision at DeepSeekGate.select (top-k ids) and DeepSeekGate.combine
(route weights). Engram rows come from the producer's own release tables. No entries are written. Same output format
as cpu_routes.py (routes_<key>.npz {L<i>_idx int16 [S, k], L<i>_w f32 [S, k]} + routes.json), so routing_dump.py
--from-routes reads either.

Resumable for a borrowed GPU: rows run in groups of --group (layer-major inside a group); a group's files are written
only after all its layers finish (atomic rename); finished keys are skipped on rerun. The gate records of a layer are
split back per sequence: either one select call per sequence (lengths in group order) or one call over the
concatenated group (split by the sequence lengths); anything else fails loudly.

  PYTHONPATH=~/bundle/code python cuda_routes.py --root STQ_PACK --rows rows.npz --out DIR [--group 5] [--keys F]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keys", default="")
    ap.add_argument("--group", type=int, default=5)
    ap.add_argument("--layers", type=int, default=36)
    a = ap.parse_args()
    import torch
    torch.set_grad_enabled(False)
    from dsv41 import prefix_stq, moe as moe_mod
    from dsv41 import prefix as sp

    root = Path(os.path.expanduser(a.root))
    out = Path(os.path.expanduser(a.out))
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads((root / "config.json").read_text())["text_config"]
    top_k = int(config["num_experts_per_tok"])
    z = np.load(os.path.expanduser(a.rows))
    keys = sorted(k[4:] for k in z.files if k.startswith("row_"))
    if a.keys:
        keys = [w.strip() for w in Path(os.path.expanduser(a.keys)).read_text().split() if w.strip()]
    rows = {k: z[f"row_{k}"].reshape(-1).astype(np.int64) for k in keys}

    rec = {"on": False, "sel": [], "w": []}
    orig_select, orig_combine = moe_mod.DeepSeekGate.select, moe_mod.DeepSeekGate.combine

    def select(self, scores):
        idx = orig_select(self, scores)
        if rec["on"]:
            rec["sel"].append(idx.detach().to("cpu").clone())
        return idx

    def combine(self, scores, indices):
        w = orig_combine(self, scores, indices)
        if rec["on"]:
            rec["w"].append(w.detach().to(torch.float32).to("cpu").clone())
        return w
    moe_mod.DeepSeekGate.select, moe_mod.DeepSeekGate.combine = select, combine

    prefix_stq._sp.install()
    prod = prefix_stq.StqPrefixProducer(root, boundary=36, device="cuda")
    meta_p = out / "routes.json"
    binding = {"tool": "cuda_routes", "producer_numerics": "dsv41-cuda (prefix_stq layer_major_step, device cuda)",
               "dsv41_source_sha256": sp.source_sha256(), "stq_source_sha256": prefix_stq._sp.stq_source_sha256(),
               "numerics": prod.numerics(), "torch": torch.__version__,
               "device": f"cuda ({torch.cuda.get_device_name(0)}, {platform.platform()})",
               "rows_sha256": hashlib.sha256(Path(os.path.expanduser(a.rows)).read_bytes()).hexdigest(),
               "layers": list(range(a.layers)), "top_k": top_k, "group": a.group, "rows": {}}
    if meta_p.exists():
        old = json.loads(meta_p.read_text())
        for k in ("dsv41_source_sha256", "stq_source_sha256", "rows_sha256", "layers"):
            if old.get(k) != binding[k]:
                raise SystemExit(f"{meta_p}: {k} differs; use a fresh --out")
        binding["rows"] = old.get("rows", {})

    todo = [k for k in keys if not (out / f"routes_{k}.npz").exists()]
    print(f"{len(keys)} rows, {len(todo)} to route, group {a.group}", flush=True)
    for g0 in range(0, len(todo), a.group):
        grp = todo[g0:g0 + a.group]
        lens = [len(rows[k]) for k in grp]
        per = {k: {} for k in grp}
        t0 = time.monotonic()

        states = [prod.initial_state(rows[k]) for k in grp]
        hashes = [prod.hashes(rows[k]) for k in grp]
        from dsv41.prefix_cuda import layer_major_step
        for i in range(a.layers):
            block = prod.build_layer(i)
            eng = [prod.engram_rows(i, h) for h in hashes] if i in config["engram_layer_ids"] else None
            rec["on"], rec["sel"], rec["w"] = True, [], []
            states = layer_major_step(block, states, eng, device=prod.device, state_device=prod.state_device,
                                      bank=prod.bank, depth=prod.depth, consume=True)
            rec["on"] = False
            del block, eng
            prod.bank.discard()
            sel = [s.reshape(-1, top_k) for s in rec["sel"]]
            ws = [w.reshape(-1, top_k) for w in rec["w"]]
            if [s.shape[0] for s in sel] == lens and [w.shape[0] for w in ws] == lens:
                parts = list(zip(sel, ws))
            elif len(sel) == 1 and len(ws) == 1 and sel[0].shape[0] == sum(lens) == ws[0].shape[0]:
                cut = np.cumsum([0] + lens)
                parts = [(sel[0][cut[j]:cut[j + 1]], ws[0][cut[j]:cut[j + 1]]) for j in range(len(grp))]
            else:
                raise SystemExit(f"layer {i}: gate records {[tuple(s.shape) for s in sel]} / "
                                 f"{[tuple(w.shape) for w in ws]} do not split into sequences {lens}")
            for k, (s, w) in zip(grp, parts):
                per[k][f"L{i}_idx"] = s.numpy().astype(np.int16)
                per[k][f"L{i}_w"] = w.numpy().astype(np.float32)
        del states
        dt = time.monotonic() - t0
        for k in grp:
            tmp = out / f".routes_{k}.tmp.npz"
            np.savez(tmp, **per[k])
            os.replace(tmp, out / f"routes_{k}.npz")
            binding["rows"][k] = {"S": len(rows[k]), "group_seconds": round(dt, 1),
                                  "sha256": hashlib.sha256((out / f"routes_{k}.npz").read_bytes()).hexdigest()}
        meta_p.write_text(json.dumps(binding, indent=1))
        print(f"{time.strftime('%F %T')} group {g0 // a.group}: {len(grp)} rows / {sum(lens)} tokens in {dt:.0f}s "
              f"keys {','.join(grp)}", flush=True)
    meta_p.write_text(json.dumps(binding, indent=1))
    print("done", flush=True)


if __name__ == "__main__":
    main()
