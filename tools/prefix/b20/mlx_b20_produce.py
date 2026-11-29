#!/usr/bin/env python3
"""GPU (MLX) boundary-20 entry producer for TRAINING / eval rows: MlxPrefixProducer (layers 0..19, spec port) ->
exl3-frozen-prefix-disk-v1 entries, producer "mlx-stq", stored exactly as the CPU producer stores boundary 20 (kv0-kv3
empty: layer 20 recomputes them). Validated against the CPU spec producer on 2026-11-27: the difference is the model's
own rounding sensitivity (a 1-ulp perturbation of the CPU reference lands as far away; docs/LOOP_SFT_PILOT_2026-11-27.md).
Rows whose entry exists are skipped; groups are formed by a token budget.

  MLX_METAL_GPU_ARCH=applegpu_g16s tools/with_gpu_lock.sh mlx-b20 -- python tools/prefix/b20/mlx_b20_produce.py \
      --view <unpadded mlx view> --rows rows.npz --sidecars sidecars --keys keys.txt --out entries-gpu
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

TREE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(TREE / "src"))
sys.path.insert(0, str(TREE / "tools" / "prefix"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", required=True, help="pack 2.0 view with unpadded model-trunk-{L} / model-layer-{L} aliases")
    ap.add_argument("--rows", required=True)
    ap.add_argument("--sidecars", default=None, help="sidecars dir (required unless --sushi-engram is set)")
    ap.add_argument("--sushi-engram", action="store_true",
                    help="read Engram rows directly from view/engram-model-0004{7,8}-of-00048.safetensors (SushiContainer)")
    ap.add_argument("--keys", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--group-tokens", type=int, default=32768)
    ap.add_argument("--run-id", default="mlx-b20")
    ap.add_argument("--start-floor-gb", type=float, default=100)
    ap.add_argument("--stop-floor-gb", type=float, default=60)
    ap.add_argument("--allow-studio", action="store_true", help="the writer refuses the Studio unless set (as the CPU producer)")
    a = ap.parse_args()

    import mlx.core as mx
    from exl3_mlx.prefix import engram_rows as er
    from exl3_mlx.prefix.producer import MlxPrefixProducer
    from exl3_mlx.prefix.writer import MlxPrefixWriter, entry_name
    from mlx_produce_test import MultiSidecar

    view = Path(os.path.expanduser(a.view))
    config = json.loads((view / "config.json").read_text())["text_config"]
    mpath = view / "engram" / "engram-manifest.json"
    manifest = json.loads(mpath.read_text())
    token_map = er.load_token_map(view, config)
    layout = er.layout_from_manifest(config, manifest)
    msha = hashlib.sha256(mpath.read_bytes()).hexdigest()
    z = np.load(os.path.expanduser(a.rows))
    out = Path(os.path.expanduser(a.out))
    moved_f = out / ".moved_elsewhere"  # rows relayed to the M5 and removed here by a verified move: never remade
    rows = {}

    def pending():
        """Re-read the key file (it may be capped while this runs) and return the rows still to make, in order."""
        keys = [k.strip() for k in Path(os.path.expanduser(a.keys)).read_text().split() if k.strip()]
        for k in keys:
            if k not in rows:
                rows[k] = z[f"row_{k}"].reshape(-1).astype(np.int64)
        moved = set(moved_f.read_text().split()) if moved_f.exists() else set()
        return keys, [k for k in keys if not (out / entry_name(rows[k]) / "entry.json").exists()
                      and entry_name(rows[k]) not in moved]

    keys, todo = pending()
    if sys.platform == "darwin":
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                              check=True).stdout.strip()
    else:
        g = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True)
        chip = (g.stdout.splitlines()[0].strip() if g.returncode == 0 and g.stdout.strip()
                else (platform.processor() or platform.machine() or "linux-gpu"))
    binding = {"producer": "mlx-stq", "producer_version": 1, "boundary": 20,
               "key": {"tokens": "input_ids[:-1]", "training": True, "checkpoint_blocks": True},
               "kv0_kv1_kv2_kv3": "empty (boundary 20: layer 20 recomputes kv, index keys, candidates and selection)",
               "weights_format": "stq", "device": f"gpu (mlx {mx.__version__}, {chip})",
               "numerics": {"layers_0_19": "exl3_mlx.prefix.layers (spec port), per-row GEMMs"},
               "validation": "docs/LOOP_SFT_PILOT_2026-11-27.md (GPU producer check: within the CPU spec's 1-ulp noise floor)"}
    w = MlxPrefixWriter(str(out), binding, run_id=a.run_id, host_id=platform.node(), producer="mlx-stq",
                        producer_class="mlx-stq/" + "-".join(chip.lower().split()),
                        start_floor_gb=a.start_floor_gb, stop_floor_gb=a.stop_floor_gb, allow_studio=a.allow_studio)
    print(f"{time.strftime('%F %T')} {len(keys)} rows, {len(todo)} to produce", flush=True)
    def next_group(todo):
        g, n = [], 0
        for k in todo:
            t = len(rows[k])
            if g and n + t > a.group_tokens:
                break
            g.append(k)
            n += t
        return g

    if not a.sidecars and not a.sushi_engram:
        raise SystemExit("pass either --sidecars DIR or --sushi-engram")
    sushi_eng = (er.SushiContainer({1: view / "engram-model-00047-of-00048.safetensors",
                                    14: view / "engram-model-00048-of-00048.safetensors"}, config)
                 if a.sushi_engram else None)

    while True:
        _, todo = pending()  # the key file is re-read before every group, as the CPU producer does
        g = next_group(todo)
        if not g:
            break
        toks = [rows[k] for k in g]
        if sushi_eng is not None:
            sides = [None] * len(g)
            eng_src = sushi_eng
        else:
            sides = [er.SidecarRows(Path(os.path.expanduser(a.sidecars)) / f"sidecar_{k}.npz", rows[k], token_map, config,
                                    layout, msha) for k in g]
            eng_src = MultiSidecar(sides, config["engram_layer_ids"])
        prod = MlxPrefixProducer(str(view), config, globals_path=str(view / "model-globals.safetensors"),
                                 engram_source=eng_src, token_map=token_map,
                                 layout=layout, boundary=20)
        t0 = time.monotonic()
        hs, pres, sts = prod.run(toks, log=lambda m: None)
        for k, side, h, pre, st in zip(g, sides, hs, pres, sts):
            state = MlxPrefixProducer.entry_state(h, pre, st)
            S = state["h"].shape[1]
            for nm, dt_ in (("kv0", np.uint16), ("kv1", np.uint16), ("kv3", np.uint8), ("kv2", np.int32)):
                state[nm] = np.zeros((1, S, 0), dtype=dt_)
            esrc = ({"sushi_container": True, "manifest_sha256": msha}
                    if side is None else {"sidecar_sha256": side.receipt["key"]})
            w.put(rows[k], state, group_rows=toks, engram_source=esrc,
                  numerics={"per_sequence": True})
        dt = time.monotonic() - t0
        ntok = sum(len(t) for t in toks)
        print(f"{time.strftime('%F %T')} group: {len(g)} rows / {ntok} tokens in {dt:.0f}s "
              f"({dt / ntok * 1000:.2f} ms/token) keys {','.join(g)}", flush=True)
        del hs, pres, sts, prod
        mx.clear_cache()
    print(f"{time.strftime('%F %T')} done", flush=True)


if __name__ == "__main__":
    main()
