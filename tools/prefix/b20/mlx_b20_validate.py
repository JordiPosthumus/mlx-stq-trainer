#!/usr/bin/env python3
"""Is the GPU (MLX) boundary-20 producer a drop-in for the CPU spec producer (cpu_spec_produce_swap.py)?

For rows that already have a dsv41-cpu boundary-20 entry: run MlxPrefixProducer (layers 0..19 on the GPU, spec port)
into a SCRATCH entry dir, then compare
  1. the stored state: h (bf16) max-abs / relative-L2 error per row, pre, kv2;
  2. what training sees: the stock model's (T = 1, layers 21-39 via LoopModel) log-prob of every target token from the
     CPU entry vs the GPU entry -> |delta logp| p50/p99/max and the row NLL difference;
  3. GPU producer speed (ms/token) vs the CPU producer's logged rate.
Writes <out>/validate.json. Nothing outside <out> is written; the CPU entries are only read.

  MLX_METAL_GPU_ARCH=applegpu_g16s tools/with_gpu_lock.sh mlx-b20-validate -- python tools/prefix/b20/mlx_b20_validate.py \
      --view <view> --rows-jsonl agent-train/rows.clean.jsonl --rows-npz agent-train/rows.npz \
      --sidecars agent-train/sidecars --entries agent-train/entries --keys lp000010,lp000012 --out <scratch>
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
sys.path.insert(0, str(TREE / "tools"))
sys.path.insert(0, str(TREE / "tools" / "prefix"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", required=True, help="boundary-20 producer view (pack 2.0 + engram release)")
    ap.add_argument("--rows-jsonl", required=True)
    ap.add_argument("--rows-npz", required=True)
    ap.add_argument("--sidecars", required=True)
    ap.add_argument("--entries", required=True, help="comma-separated roots holding the CPU entries")
    ap.add_argument("--keys", required=True, help="comma-separated row keys (lpNNNNNN)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import mlx.core as mx
    from exl3_mlx import loop as LP
    from exl3_mlx import stqtrain as T
    from exl3_mlx.prefix import engram_rows as er
    from exl3_mlx.prefix.producer import MlxPrefixProducer
    from exl3_mlx.prefix.writer import MlxPrefixWriter
    from mlx_produce_test import MultiSidecar

    view = Path(os.path.expanduser(a.view))
    config = json.loads((view / "config.json").read_text())["text_config"]
    mpath = view / "engram" / "engram-manifest.json"
    manifest = json.loads(mpath.read_text())
    token_map = er.load_token_map(view, config)
    layout = er.layout_from_manifest(config, manifest)
    msha = hashlib.sha256(mpath.read_bytes()).hexdigest()
    z = np.load(os.path.expanduser(a.rows_npz))
    keys = [k.strip() for k in a.keys.split(",") if k.strip()]
    toks = [z[f"row_{k}"].reshape(-1).astype(np.int64) for k in keys]
    sides = [er.SidecarRows(Path(a.sidecars) / f"sidecar_{k}.npz", t, token_map,
                            config, layout, msha) for k, t in zip(keys, toks)]
    src = MultiSidecar(sides, config["engram_layer_ids"])
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                          check=True).stdout.strip()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    prod = MlxPrefixProducer(str(view), config, globals_path=str(view / "model-globals.safetensors"),
                             engram_source=src, token_map=token_map, layout=layout, boundary=20)
    binding = {"producer": "mlx-stq", "producer_version": 1, "boundary": 20,
               "key": {"tokens": "input_ids[:-1]", "training": True, "checkpoint_blocks": True},
               "weights_format": "stq", "device": f"gpu (mlx {mx.__version__}, {chip})",
               "numerics": {"layers_0_19": "exl3_mlx.prefix.layers (spec port)"},
               "use": "VALIDATION ONLY (mlx_b20_validate.py); never mixed with dsv41-cpu"}
    w = MlxPrefixWriter(str(out / "entries"), binding, run_id="mlx-b20-validate", host_id=platform.node(),
                        producer="mlx-stq", producer_class="mlx-stq/" + "-".join(chip.lower().split()),
                        start_floor_gb=15, stop_floor_gb=10)
    mx.reset_peak_memory()
    t0 = time.monotonic()
    hs, pres, sts = prod.run(toks)
    dt = time.monotonic() - t0
    peak = mx.get_peak_memory() / 2**30
    ntok = int(sum(len(t) for t in toks))
    cpu_idx = T.index_entries(*[Path(r) for r in a.entries.split(",")])
    rep = {"keys": keys, "tokens": ntok, "gpu_seconds": round(dt, 1), "gpu_ms_per_token": round(dt / ntok * 1000, 2),
           "gpu_peak_gb": round(peak, 2), "chip": chip, "rows": {}}
    def load_state(path):  # bf16 arrays: numpy has no bfloat16, so read through MLX and keep the raw bits
        out = {}
        for nm, v in mx.load(str(path)).items():
            out[nm] = np.array(v.view(mx.uint16)) if v.dtype == mx.bfloat16 else np.array(v)
        return out
    for k, t, h, pre, st in zip(keys, toks, hs, pres, sts):
        state = MlxPrefixProducer.entry_state(h, pre, st)
        S = state["h"].shape[1]
        for nm, dt_ in (("kv0", np.uint16), ("kv1", np.uint16), ("kv3", np.uint8), ("kv2", np.int32)):
            state[nm] = np.zeros((1, S, 0), dtype=dt_)  # as the CPU producer stores them at boundary 20 (layer 20
            # recomputes kv / index keys / candidates / selection from its own input before any read)
        w.put(t, state, group_rows=toks, engram_source={"sidecar_sha256": sides[keys.index(k)].receipt["key"]},
              numerics={"per_sequence": True})
        cpu_dir = cpu_idx[T.tokens_hex(t)]
        cpu = load_state(cpu_dir / "state.safetensors")
        hc = cpu["h"].view(np.uint16).astype(np.uint32) << 16
        hg = state["h"].astype(np.uint32) << 16
        hc, hg = hc.view(np.float32), hg.view(np.float32)
        d = np.abs(hc - hg)
        rel = float(np.linalg.norm(hc - hg) / max(np.linalg.norm(hc), 1e-30))
        rep["rows"][k] = {"S": int(S), "h_max_abs": float(d.max()), "h_rel_l2": rel,
                          "h_bit_equal_frac": float(np.mean(cpu["h"].view(np.uint16) == state["h"])),
                          "pre_max_abs": float(np.abs(cpu["pre"].astype(np.float32) - state["pre"].astype(np.float32)).max()),
                          "kv2_equal": bool(cpu["kv2"].shape == state["kv2"].shape and
                                            np.array_equal(cpu["kv2"], state["kv2"])),
                          "kv2_shapes": [list(cpu["kv2"].shape), list(state["kv2"].shape)]}
        print(json.dumps({k: rep["rows"][k]}), flush=True)
    del hs, pres, sts
    mx.clear_cache()
    # what training sees: stock T = 1 log-probs of the targets through layers 21-39 from either entry
    gpu_idx = T.index_entries(out / "entries")
    spec = LP.LoopSpec(24, 32, passes=1, lora_mode="stem")
    m = LP.LoopModel(str(view), spec, layers=range(21, 40), boundary=20, frozen_spec_layers=(20,))
    m.set_loop(m.new_loop())
    none = {L: {} for L in m.layers}
    allrows = [json.loads(x) for x in Path(a.rows_jsonl).read_text().splitlines() if x.strip()]
    byhex = {T.tokens_hex(r["input_ids"][:-1]): r for r in allrows}
    deltas, nll = [], {}
    for k, t in zip(keys, toks):
        r = byhex[T.tokens_hex(t)]
        rc, rg = dict(r, entry=cpu_idx[T.tokens_hex(t)]), dict(r, entry=gpu_idx[T.tokens_hex(t)])
        lc = np.asarray(m.logprobs_batched([rc], none, 2.0)[0], np.float64)
        lg = np.asarray(m.logprobs_batched([rg], none, 2.0)[0], np.float64)
        dd = np.abs(lc - lg)
        deltas.append(dd)
        nll[k] = {"nll_cpu": float(-lc.mean()), "nll_gpu": float(-lg.mean()), "nll_diff": float(-lg.mean() + lc.mean()),
                  "dlogp_p50": float(np.percentile(dd, 50)), "dlogp_p99": float(np.percentile(dd, 99)),
                  "dlogp_max": float(dd.max())}
        print(json.dumps({k: nll[k]}), flush=True)
    allv = np.concatenate(deltas)
    rep["logprob"] = {"rows": nll, "all": {"targets": int(allv.size), "dlogp_p50": float(np.percentile(allv, 50)),
                                           "dlogp_p99": float(np.percentile(allv, 99)), "dlogp_max": float(allv.max()),
                                           "mean_abs_nll_diff": float(np.mean([abs(v["nll_diff"]) for v in nll.values()]))}}
    (out / "validate.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({"gpu_ms_per_token": rep["gpu_ms_per_token"], "gpu_peak_gb": rep["gpu_peak_gb"],
                      **rep["logprob"]["all"]}), flush=True)


if __name__ == "__main__":
    main()
