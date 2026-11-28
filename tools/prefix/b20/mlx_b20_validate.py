#!/usr/bin/env python3
"""Is the GPU (MLX) boundary-20 producer a drop-in for the CPU spec producer (cpu_spec_produce_swap.py)?

For rows that already have a dsv41-cpu boundary-20 entry: run MlxPrefixProducer (layers 0..19 on the GPU, spec port)
into a SCRATCH entry dir (or reuse GPU entries made earlier, --gpu-entries), then compare
  1. the stored state: h (bf16) max-abs / relative-L2 error per row, pre, kv2. Token 0 (BOS) carries ~99% of
     ||h||^2 at 0.6k tokens and ~75% at 16k (its norm is ~250x the median token's), so the whole-row relative L2 is
     mostly the BOS error on short rows and grows with length even at a constant per-token error: the per-token
     relative errors (BOS excluded, median / p90 per sequence quarter) are the length-fair numbers;
  2. what training sees: the stock model's (T = 1, layers 21-39 via LoopModel) log-prob of every target token from the
     CPU entry vs the GPU entry -> |delta logp| p50/p99/max and the row NLL difference (needs layers 21-39 in --view;
     --skip-logprob on a host that holds only layers 0-19);
  3. GPU producer speed (ms/token) vs the CPU producer's logged rate.
--control-entries: the same comparisons for a CONTROL producer's entries of the same rows against the same CPU
entries - the noise floor. tools/prefix/b20/cpu_noise_control.py makes them: the CPU spec itself with +-1 bf16 ulp
on a fraction of the state after layer 0 (2026-11-27: the boundary-20 state amplifies that as much as the GPU port's
rounding differences, so the GPU numbers are judged against this floor, not against zero).
Writes <out>/validate.json. Nothing outside <out> is written; the CPU (and control) entries are only read.

  MLX_METAL_GPU_ARCH=applegpu_g16s tools/with_gpu_lock.sh mlx-b20-validate -- python tools/prefix/b20/mlx_b20_validate.py \
      --view <view> --rows-jsonl agent-train/rows.clean.jsonl --rows-npz agent-train/rows.npz \
      --sidecars agent-train/sidecars --entries agent-train/entries --keys lp000010,lp000012 --out <scratch> \
      [--control-entries <noise-control entries>] [--gpu-entries <earlier GPU entries>] [--skip-logprob]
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


# ---------------------------------------------------------------------------------------------------------- metrics
def bf16_to_f32(bits) -> np.ndarray:
    """bf16 stored as uint16 bits -> float32 (exact)."""
    return (np.asarray(bits).view(np.uint16).astype(np.uint32) << 16).view(np.float32)


def token_sums(x, ref, chunk=512):
    """Per-token sums of squares of (x - ref) and of ref (float64) over all but the token axis 0 (chunked)."""
    n = x.shape[0]
    d2, n2 = np.empty(n), np.empty(n)
    for i in range(0, n, chunk):
        xi, ri = x[i:i + chunk].astype(np.float64), ref[i:i + chunk].astype(np.float64)
        d2[i:i + chunk] = ((xi - ri) ** 2).reshape(xi.shape[0], -1).sum(-1)
        n2[i:i + chunk] = (ri ** 2).reshape(ri.shape[0], -1).sum(-1)
    return d2, n2


def quarter_edges(n, parts=4):
    return np.linspace(0, n, parts + 1).astype(int)


def state_metrics(h, ref_h, pre, ref_pre):
    """h / ref_h float32 [S, hc, D] (one row), pre / ref_pre [S, hc]. Whole-row and per-token errors (see module doc)."""
    d2, n2 = token_sums(h, ref_h)
    tok = np.sqrt(d2 / np.maximum(n2, 1e-30))
    rest = tok[1:]
    e = quarter_edges(rest.size)
    return {"h_rel_l2": float(np.sqrt(d2.sum() / max(n2.sum(), 1e-30))),
            "h_rel_l2_excl_bos": float(np.sqrt(d2[1:].sum() / max(n2[1:].sum(), 1e-30))),
            "bos_norm_share": float(n2[0] / max(n2.sum(), 1e-30)),
            "bos_rel": float(tok[0]),
            "tok_rel_median_p90_by_quarter": [[round(float(np.median(rest[i:j])), 5),
                                               round(float(np.percentile(rest[i:j], 90)), 5)]
                                              for i, j in zip(e[:-1], e[1:]) if j > i],
            "tok_rel_median": float(np.median(rest)) if rest.size else 0.0,
            "h_max_abs": float(np.abs(h - ref_h).max()),
            "h_bit_equal_frac": float(np.mean(h == ref_h)),
            "pre_max_abs": float(np.abs(np.asarray(pre, np.float32) - np.asarray(ref_pre, np.float32)).max())}


def dlogp_metrics(lp, ref_lp):
    """Per-token log-probs of one row (float64) vs the reference's."""
    dd = np.abs(lp - ref_lp)
    e = quarter_edges(len(dd))
    return {"nll_ref": float(-ref_lp.mean()), "nll": float(-lp.mean()), "nll_diff": float(-lp.mean() + ref_lp.mean()),
            "dlogp_p50": float(np.percentile(dd, 50)), "dlogp_p99": float(np.percentile(dd, 99)),
            "dlogp_max": float(dd.max()),
            "mean_abs_dlogp_by_quarter": [round(float(dd[i:j].mean()), 5) for i, j in zip(e[:-1], e[1:]) if j > i]}


def pooled(rows: dict, deltas: list):
    allv = np.concatenate(deltas)
    return {"targets": int(allv.size), "dlogp_p50": float(np.percentile(allv, 50)),
            "dlogp_p99": float(np.percentile(allv, 99)), "dlogp_max": float(allv.max()),
            "mean_abs_nll_diff": float(np.mean([abs(v["nll_diff"]) for v in rows.values()])),
            "mean_nll_diff": float(np.mean([v["nll_diff"] for v in rows.values()]))}


def stock_loop_spec(LP):
    """The stock model's LoopSpec. LoopSpec.check refuses passes < 2 (a loop trains >= 2 passes), so it is built with
    a trained depth and the model is set to ONE pass after construction (LoopModel.passes = 1 = the stock model in
    stem mode)."""
    return LP.LoopSpec(24, 32, passes=3, lora_mode="stem")


# ------------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", required=True, help="boundary-20 producer view (pack 2.0 + engram release)")
    ap.add_argument("--rows-jsonl", default="", help="rows with input_ids / loss_start (the log-prob step)")
    ap.add_argument("--rows-npz", required=True)
    ap.add_argument("--sidecars", required=True)
    ap.add_argument("--entries", required=True, help="comma-separated roots holding the CPU entries")
    ap.add_argument("--keys", required=True, help="comma-separated row keys (lpNNNNNN)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--control-entries", default="", help="comma-separated roots of a control producer's entries "
                    "(e.g. cpu_noise_control.py) for the same rows: the noise floor")
    ap.add_argument("--gpu-entries", default="", help="reuse these GPU entries (comma-separated roots) instead of "
                    "running the GPU producer (e.g. made on another host)")
    ap.add_argument("--skip-logprob", action="store_true", help="state comparison only (no layers 21-39 here)")
    ap.add_argument("--start-floor-gb", type=float, default=15.0, help="GPU entry writer's disk floors")
    ap.add_argument("--stop-floor-gb", type=float, default=10.0)
    a = ap.parse_args()
    if not a.skip_logprob and not a.rows_jsonl:
        raise SystemExit("--rows-jsonl is needed for the log-prob step (or pass --skip-logprob)")

    import mlx.core as mx
    from exl3_mlx import stqtrain as T

    view = Path(os.path.expanduser(a.view))
    config = json.loads((view / "config.json").read_text())["text_config"]
    z = np.load(os.path.expanduser(a.rows_npz))
    keys = [k.strip() for k in a.keys.split(",") if k.strip()]
    toks = [z[f"row_{k}"].reshape(-1).astype(np.int64) for k in keys]
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                          check=True).stdout.strip()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cpu_idx = T.index_entries(*[Path(r) for r in a.entries.split(",")])
    ctl_idx = T.index_entries(*[Path(r) for r in a.control_entries.split(",")]) if a.control_entries else None
    ntok = int(sum(len(t) for t in toks))
    rep = {"keys": keys, "tokens": ntok, "chip": chip, "rows": {}}

    def load_state(path):  # bf16 arrays: numpy has no bfloat16, so read through MLX and keep the raw bits
        res = {}
        for nm, v in mx.load(str(path)).items():
            res[nm] = np.array(v.view(mx.uint16)) if v.dtype == mx.bfloat16 else np.array(v)
        return res

    if a.gpu_entries:
        gpu_idx = T.index_entries(*[Path(r) for r in a.gpu_entries.split(",")])
        gstates = [load_state(gpu_idx[T.tokens_hex(t)] / "state.safetensors") for t in toks]
        rep["gpu_entries"] = a.gpu_entries
    else:
        from exl3_mlx.prefix import engram_rows as er
        from exl3_mlx.prefix.producer import MlxPrefixProducer
        from exl3_mlx.prefix.writer import MlxPrefixWriter
        from mlx_produce_test import MultiSidecar

        mpath = view / "engram" / "engram-manifest.json"
        manifest = json.loads(mpath.read_text())
        token_map = er.load_token_map(view, config)
        layout = er.layout_from_manifest(config, manifest)
        msha = hashlib.sha256(mpath.read_bytes()).hexdigest()
        sides = [er.SidecarRows(Path(a.sidecars) / f"sidecar_{k}.npz", t, token_map,
                                config, layout, msha) for k, t in zip(keys, toks)]
        src = MultiSidecar(sides, config["engram_layer_ids"])
        prod = MlxPrefixProducer(str(view), config, globals_path=str(view / "model-globals.safetensors"),
                                 engram_source=src, token_map=token_map, layout=layout, boundary=20)
        binding = {"producer": "mlx-stq", "producer_version": 1, "boundary": 20,
                   "key": {"tokens": "input_ids[:-1]", "training": True, "checkpoint_blocks": True},
                   "weights_format": "stq", "device": f"gpu (mlx {mx.__version__}, {chip})",
                   "numerics": {"layers_0_19": "exl3_mlx.prefix.layers (spec port)"},
                   "use": "VALIDATION ONLY (mlx_b20_validate.py); never mixed with dsv41-cpu"}
        w = MlxPrefixWriter(str(out / "entries"), binding, run_id="mlx-b20-validate", host_id=platform.node(),
                            producer="mlx-stq", producer_class="mlx-stq/" + "-".join(chip.lower().split()),
                            start_floor_gb=a.start_floor_gb, stop_floor_gb=a.stop_floor_gb)
        mx.reset_peak_memory()
        t0 = time.monotonic()
        hs, pres, sts = prod.run(toks)
        dt = time.monotonic() - t0
        rep.update({"gpu_seconds": round(dt, 1), "gpu_ms_per_token": round(dt / ntok * 1000, 2),
                    "gpu_peak_gb": round(mx.get_peak_memory() / 2**30, 2),
                    "gpu_layer_seconds": [r["seconds"] for r in prod.layer_stats]})
        gstates = []
        for k, t, h, pre, st in zip(keys, toks, hs, pres, sts):
            state = MlxPrefixProducer.entry_state(h, pre, st)
            S = state["h"].shape[1]
            for nm, dt_ in (("kv0", np.uint16), ("kv1", np.uint16), ("kv3", np.uint8), ("kv2", np.int32)):
                state[nm] = np.zeros((1, S, 0), dtype=dt_)  # as the CPU producer stores them at boundary 20 (layer
                # 20 recomputes kv / index keys / candidates / selection from its own input before any read)
            w.put(t, state, group_rows=toks, engram_source={"sidecar_sha256": sides[keys.index(k)].receipt["key"]},
                  numerics={"per_sequence": True})
            gstates.append(state)
        del hs, pres, sts
        mx.clear_cache()
    for k, t, gs in zip(keys, toks, gstates):
        cpu = load_state(cpu_idx[T.tokens_hex(t)] / "state.safetensors")
        hc, pc = bf16_to_f32(cpu["h"])[0], cpu["pre"][0]
        row = {"S": int(len(t)), **state_metrics(bf16_to_f32(gs["h"])[0], hc, gs["pre"][0], pc),
               "kv2_equal": bool(cpu["kv2"].shape == gs["kv2"].shape and np.array_equal(cpu["kv2"], gs["kv2"])),
               "kv2_shapes": [list(cpu["kv2"].shape), list(gs["kv2"].shape)]}
        if ctl_idx is not None:
            ctl = load_state(ctl_idx[T.tokens_hex(t)] / "state.safetensors")
            row["control"] = state_metrics(bf16_to_f32(ctl["h"])[0], hc, ctl["pre"][0], pc)
        rep["rows"][k] = row
        print(json.dumps({k: row}), flush=True)
    if a.skip_logprob:
        (out / "validate.json").write_text(json.dumps(rep, indent=1))
        print(json.dumps({"written": str(out / "validate.json"), "logprob": "skipped",
                          "gpu_ms_per_token": rep.get("gpu_ms_per_token")}), flush=True)
        return
    # what training sees: stock T = 1 log-probs of the targets through layers 21-39 from either entry
    from exl3_mlx import loop as LP

    gpu_idx = T.index_entries(*([Path(r) for r in a.gpu_entries.split(",")] if a.gpu_entries else [out / "entries"]))
    m = LP.LoopModel(str(view), stock_loop_spec(LP), layers=range(21, 40), boundary=20, frozen_spec_layers=(20,))
    m.passes = 1
    m.set_loop(m.new_loop())
    none = {L: {} for L in m.layers}
    allrows = [json.loads(x) for x in Path(a.rows_jsonl).read_text().splitlines() if x.strip()]
    byhex = {T.tokens_hex(r["input_ids"][:-1]): r for r in allrows}
    res = {"gpu": ({}, []), **({"control": ({}, [])} if ctl_idx is not None else {})}
    for k, t in zip(keys, toks):
        r = byhex[T.tokens_hex(t)]
        lc = np.asarray(m.logprobs_batched([dict(r, entry=cpu_idx[T.tokens_hex(t)])], none, 2.0)[0], np.float64)
        for name, idx in (("gpu", gpu_idx), ("control", ctl_idx)):
            if name not in res:
                continue
            lx = np.asarray(m.logprobs_batched([dict(r, entry=idx[T.tokens_hex(t)])], none, 2.0)[0], np.float64)
            res[name][0][k] = dlogp_metrics(lx, lc)
            res[name][1].append(np.abs(lx - lc))
            print(json.dumps({k: {name: res[name][0][k]}}), flush=True)
    rep["logprob"] = {"rows": res["gpu"][0], "all": pooled(*res["gpu"])}
    if "control" in res:
        rep["logprob_control"] = {"rows": res["control"][0], "all": pooled(*res["control"])}
    (out / "validate.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({"gpu_ms_per_token": rep.get("gpu_ms_per_token"), "gpu_peak_gb": rep.get("gpu_peak_gb"),
                      "gpu": rep["logprob"]["all"], **({"control": rep["logprob_control"]["all"]}
                                                       if "logprob_control" in rep else {})}), flush=True)


if __name__ == "__main__":
    main()
