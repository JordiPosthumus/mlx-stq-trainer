#!/usr/bin/env python3
"""Compute the deduplicated global union of Engram row IDs needed by `rows.npz` (and optional `keys.txt`).

Writes `plan.json` (`{"1": [...], "14": [...]}`) for `extract_engram_remote.py --plan`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

TREE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TREE / "src"))
from exl3_mlx.prefix import engram_rows as er  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--token-map", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--keys", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    raw_cfg = json.loads((Path(a.model) / "config.json").read_text())
    cfg = raw_cfg.get("text_config", raw_cfg)
    token_map = er.load_token_map(Path(a.token_map), cfg)
    layout = er.hash_layout(cfg)

    z = np.load(a.rows)
    if a.keys:
        want = [k.strip() for k in Path(a.keys).read_text().split() if k.strip()]
        names = [f"row_{k}" for k in want if f"row_{k}" in z]
    else:
        names = sorted(z.files)

    sets = {lid: [] for lid in cfg["engram_layer_ids"]}
    total_toks = 0
    for name in names:
        toks = np.asarray(z[name], dtype=np.int64).reshape(1, -1)
        total_toks += toks.shape[1]
        hashes = er.hash_ids(toks, token_map, cfg, layout)
        for li, lid in enumerate(cfg["engram_layer_ids"]):
            sets[lid].append(np.unique(hashes[:, :, li]))

    plan = {}
    summary = {"rows": len(names), "total_tokens": total_toks, "layers": {}}
    for lid in cfg["engram_layer_ids"]:
        u = np.unique(np.concatenate(sets[lid])) if sets[lid] else np.empty((0,), dtype=np.int64)
        plan[str(lid)] = u.tolist()
        summary["layers"][str(lid)] = {"unique_rows": int(len(u)), "blob_mb": round(len(u) * 264 / 1e6, 2)}

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(plan))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
