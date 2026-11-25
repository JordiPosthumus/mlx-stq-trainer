#!/usr/bin/env python3
"""Engram sidecars for any rows.npz (row_<key> = int64 prefix ids): m5_b20_sidecars.py with the paths as arguments,
for the loop eval set (tools/loop_eval_build.py). CPU; skips rows whose sidecar exists; never deletes.

  python tools/prefix/b20/sidecars_for_rows.py --rows evalset/rows.npz --out <sidecars dir> \
      --release /Volumes/Mover/model-work/deepseek-v41-1017.noindex/model \
      --pack ~/.sushi/models/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw --token-map ~/kforge-prefix/work/tok
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from exl3_mlx.prefix import engram_rows as er  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--release", required=True, help="the release checkpoint dir (Engram tables)")
    ap.add_argument("--pack", required=True, help="the STQ pack dir (config.json)")
    ap.add_argument("--token-map", required=True, help="dir holding the Engram token map")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    cfg = er.text_config(Path(a.pack).expanduser())
    tm = er.load_token_map(Path(a.token_map).expanduser(), cfg)
    rel = er.ReleaseTables(Path(a.release).expanduser(), cfg)
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(a.rows)
    keys = sorted(z.files)
    t0 = time.time()
    for i, name in enumerate(keys):
        k = name[4:]
        p = out / f"sidecar_{k}.npz"
        if p.exists():
            continue
        tmp = out / f".tmp_sidecar_{k}.npz"
        r = er.build_sidecar(tmp, z[name], tm, cfg, rel.layout, rel, workers=a.workers)
        tmp.rename(p)
        print(i + 1, len(keys), k, r["key"][:16], round(time.time() - t0, 1), flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
