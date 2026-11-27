"""GPU (MLX) prefix producer test driver: MlxPrefixProducer over a group of rows -> exl3-frozen-prefix-disk-v1 entries
(producer "mlx-stq", class "mlx-stq/<chip>") in a SCRATCH dir, plus per-layer timing. Training-row experiments only
(K/runs/prefix-speedup/PREREG_2026-10-31.md, test 2); never mixed with dsv41-cpu dirs.

  python mlx_produce_test.py --src SRC --mlxview MLXVIEW --root ROOTVIEW --rows rows.npz --keys keys.txt \
      --sidecars DIR --out OUT --run-id ID
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


class MultiSidecar:
    """Union of several rows' verified sidecars (each SidecarRows proved its id set), served by id."""

    def __init__(self, sides, layers):
        self.rows = {}
        for layer in layers:
            ids = np.concatenate([s.rows[layer][0] for s in sides])
            rec = np.concatenate([s.rows[layer][1] for s in sides])
            u, first = np.unique(ids, return_index=True)
            self.rows[layer] = (u, rec[first])

    def read_rows(self, layer, unique, workers=1):
        ids, rec = self.rows[layer]
        pos = np.searchsorted(ids, unique)
        if np.any(pos >= len(ids)) or not np.array_equal(ids[np.minimum(pos, len(ids) - 1)], unique):
            raise ValueError("Requested Engram rows are not in the sidecars")
        return rec[pos]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--mlxview", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--keys", required=True)
    ap.add_argument("--sidecars", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--start-floor-gb", type=float, default=15.0)
    ap.add_argument("--stop-floor-gb", type=float, default=12.0)
    a = ap.parse_args()
    sys.path.insert(0, os.path.expanduser(a.src))
    import mlx.core as mx
    from exl3_mlx.prefix import engram_rows as er
    from exl3_mlx.prefix.producer import MlxPrefixProducer
    from exl3_mlx.prefix.writer import MlxPrefixWriter

    root = Path(os.path.expanduser(a.root))
    config = json.loads((root / "config.json").read_text())["text_config"]
    mpath = root / "engram" / "engram-manifest.json"
    manifest = json.loads(mpath.read_text())
    token_map = er.load_token_map(root, config)
    layout = er.layout_from_manifest(config, manifest)
    msha = hashlib.sha256(mpath.read_bytes()).hexdigest()
    z = np.load(os.path.expanduser(a.rows))
    keys = [k.strip() for k in Path(os.path.expanduser(a.keys)).read_text().split() if k.strip()]
    rows = [z[f"row_{k}"].reshape(-1).astype(np.int64) for k in keys]
    sides = [er.SidecarRows(Path(os.path.expanduser(a.sidecars)) / f"sidecar_{k}.npz", r, token_map, config, layout,
                            msha) for k, r in zip(keys, rows)]
    src = MultiSidecar(sides, config["engram_layer_ids"])
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                          check=True).stdout.strip()
    pclass = "mlx-stq/" + "-".join(chip.lower().split())
    prod = MlxPrefixProducer(os.path.expanduser(a.mlxview), config, globals_path=str(root / "model-globals.safetensors"),
                             engram_source=src, token_map=token_map, layout=layout)
    binding = {"producer": "mlx-stq", "producer_version": 1, "boundary": 36,
               "key": {"tokens": "input_ids[:-1]", "training": True, "checkpoint_blocks": True},
               "kv2": "empty (the boundary layer's indexer recomputes it)", "weights_format": "stq",
               "device": f"gpu (mlx {mx.__version__}, {chip}, macOS {platform.mac_ver()[0]})",
               "numerics": {"layers_0_20": "exl3_mlx.prefix.layers (spec port)",
                            "layers_21_35": "exl3_mlx.block.Layer (zero LoRA)"},
               "use": "EXPERIMENT ONLY (speed-up test 2); never mix with dsv41-cpu"}
    w = MlxPrefixWriter(a.out, binding, run_id=a.run_id, host_id=platform.node(), producer="mlx-stq",
                        producer_class=pclass, start_floor_gb=a.start_floor_gb, stop_floor_gb=a.stop_floor_gb)
    toks = sum(len(r) for r in rows)
    mx.reset_peak_memory()
    t0 = time.monotonic()
    hs, pres, sts = prod.run(rows)
    dt = time.monotonic() - t0
    peak = mx.get_peak_memory() / 2**30
    for k, r, h, pre, st in zip(keys, rows, hs, pres, sts):
        state = MlxPrefixProducer.entry_state(h, pre, st)
        w.put(r, state, group_rows=rows, engram_source={"sidecar_sha256": [s.receipt["key"] for s in sides][keys.index(k)]},
              numerics={"per_sequence": True, "note": "MLX per-row GEMMs, group-invariant by construction"})
    res = {"keys": keys, "rows": len(rows), "tokens": toks, "seconds": round(dt, 1),
           "ms_per_token": round(dt / toks * 1000, 2), "rows_per_hour": round(len(rows) / dt * 3600, 1),
           "peak_gpu_gb": round(peak, 2), "load1": os.getloadavg()[0], "layer_stats": prod.layer_stats,
           "producer_class": pclass}
    (Path(os.path.expanduser(a.out)) / f"timing-{a.run_id}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "layer_stats"}), flush=True)


if __name__ == "__main__":
    main()
