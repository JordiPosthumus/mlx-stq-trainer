#!/usr/bin/env python3
"""Repair-pilot fast-path exactness check: ONE training step's gradient computation on N real repair rows, per variant
(OFF, OFF again, the combined fast flag set, ...), compared byte for byte against an OFF reference run. Modelled on
b20-fast's tools/b20_fastpath_check.py (kforge B20_FASTPATH); this one runs the repair PILOT config.

Pilot config (kforge plan Step 3; PLAN_REPAIRTRAIN objective sft_full): LoRA on wq_a, wq_b, wo_b of layers 21-39 only,
rank 16, alpha 32 (scale 2), no shared-expert sites, no comp_wkv, the whole Turn-2 response + EOS supervised
(b20_r0_train.load_rt_groups / sft_full_mask; cotangent 1/|M|), boundary-20 entries with layer 20 live and frozen.
The LoRA rounding mode is a process-wide setting (--lora-round, default sushi = what sushi serves; block.set_lora_round)
and is the same for every variant of one comparison (it is recorded; compare refuses a reference of another mode).

  run      (GPU, M5, under tools/with_gpu_lock.sh; one variant per process; driver: tools/rt_fastpath_driver.sh):
           MLX_METAL_GPU_ARCH=applegpu_g16s tools/with_gpu_lock.sh rtfast-<v> -- python tools/rt_fastpath_check.py run \
               --pack <view> --entries <root[,root]> --data <rt.rows.jsonl> --data-sha <sha> --train-bindings <json> \
               --variant <name> --out-dir <dir> [--ref-dir <dir>/off_a] [--adapter <exported adapter dir>] \
               [--rows 4] [--lora-round sushi] [--abort-file F] [--deadline-s 2400] [--prewarm]
  compare  (CPU, json + numpy only): PASS / FAIL + speedup + peak per item -> the RT_FASTPATH text block.

The step is the trainer's own function, b20_r0_train.step_grads (rows_grads over sub-batches of rows-per-pass 2, or 4
with fast_rpp, per-row grads folded in row order), on the positives of the first N groups of the pre-registered
data-seed-1031 permutation of the RT data. The adapter is --adapter (an exported pilot-config adapter) or, by default,
a SYNTHETIC one: stqtrain.init_lora(seed 1031) A factors with B ~ N(0, --synth-b-std) from PCG64(--synth-seed) (a fresh
B = 0 would make every LoRA delta zero: the rounding mode would be a no-op and the A gradients zero). Per variant:
per-row loss, sha256 of every per-row LoRA gradient tensor and of the log-probs, per-row route indices (sha per
layer), the folded gradient (acc.npz, fp32), s/step, PROF segments, STATS, MLX peak memory. PASS iff byte-identical
to OFF (every per-row hash, loss, log-prob and route, and the folded gradient); if OFF vs OFF itself differs (MLX
non-determinism), every item is reported FAIL-NONDETERMINISTIC (no tolerance band: the pilot adopts exact items only).
"""
import argparse
import faulthandler
import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

TREE = Path(__file__).resolve().parent.parent

PILOT = {"sites": ("wq_a", "wq_b", "wo_b"), "rank": 16, "alpha": 32.0, "seed": 1031}
# The B20_FASTPATH "combined" flag set (byte-identical on the M5 in the B20 config; result.json of
# run-20261104-234024/res/combined): every exact item that passed, expert cache 24 GB included.
COMBINED = {"fast_rpp": 4, "fast_prefetch": 4, "fast_lazy_decode": True, "fast_expert_f32": True,
            "fast_spec_batch": True, "fast_compile": True, "fast_expert_cache_gb": 24.0}
VARIANTS = {
    "off": {},
    "combined": COMBINED,
    "rpp4": {"fast_rpp": 4},
    "prefetch": {"fast_prefetch": 4},
    "lazy_decode": {"fast_lazy_decode": True},
    "expert_f32": {"fast_expert_f32": True},
    "spec_batch": {"fast_spec_batch": True},
    "compile": {"fast_compile": True},
    "expert_cache": {"fast_expert_cache_gb": 24.0},
}
ITEMS = ("combined", "rpp4", "prefetch", "lazy_decode", "expert_f32", "spec_batch", "compile", "expert_cache")
INFO_ITEMS = ("trainer_round",)  # informational: the same step in the trainer rounding (how much sushi rounding moves it)


def sha(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()[:24]


def rel_l2(ref, got):
    r, g = np.asarray(ref, np.float64), np.asarray(got, np.float64)
    nr, nd = float(np.linalg.norm(r)), float(np.linalg.norm(g - r))
    if nr == 0.0:
        return 0.0 if nd == 0.0 else float("inf")
    return nd / nr


# ------------------------------------------------------------------------------------------------ guard (job-local)
class Guard:
    """The job's own hard deadline (faulthandler: a C watchdog that dumps tracebacks and _exit()s even while the main
    thread sits in MLX) and a soft abort (the driver touches --abort-file to make the job yield or on low memory: the
    job writes ABORTED and exits at once). Exits are this process's own; nothing else is signalled."""

    def __init__(self, out, deadline_s, abort_file):
        self.out, self.abort_file = Path(out), (Path(abort_file) if abort_file else None)
        faulthandler.dump_traceback_later(float(deadline_s), exit=True)
        if self.abort_file is not None:
            threading.Thread(target=self._watch, daemon=True).start()

    def _watch(self):
        while True:
            if self.abort_file.exists():
                try:
                    (self.out / "ABORTED").write_text(f"{time.strftime('%F %T')} abort file {self.abort_file}\n")
                finally:
                    os._exit(75)
            time.sleep(2.0)


# ------------------------------------------------------------------------------------------------ setup (GPU host)
def common_args(ap):
    for f in ("--pack", "--entries", "--data", "--data-sha", "--train-bindings", "--out-dir"):
        ap.add_argument(f, required=True)
    ap.add_argument("--adapter", default=None, help="exported pilot-config adapter dir (default: synthetic, see doc)")
    ap.add_argument("--sites", default=",".join(PILOT["sites"]))
    ap.add_argument("--rank", type=int, default=PILOT["rank"])
    ap.add_argument("--alpha", type=float, default=PILOT["alpha"])
    ap.add_argument("--seed", type=int, default=PILOT["seed"], help="init_lora seed of the synthetic adapter's A")
    ap.add_argument("--synth-b-std", type=float, default=2e-3, help="synthetic adapter: B ~ N(0, std)")
    ap.add_argument("--synth-seed", type=int, default=20261107, help="synthetic adapter: B's PCG64 seed")
    ap.add_argument("--rows", type=int, default=4, help="positives of the first N groups of the permutation (one step)")
    ap.add_argument("--row-cap", type=int, default=8192)
    ap.add_argument("--mlx-cache-limit-gb", type=float, default=8)
    ap.add_argument("--abort-file", default=None)
    ap.add_argument("--deadline-s", type=float, default=2400.0, help="hard self-deadline (seconds from start)")
    ap.add_argument("--prewarm", action="store_true", help="read layers 20-39's files once (page cache)")


def pilot_lora(B, model, a):
    """(lora, info): the --adapter file (sites / rank checked) or the synthetic pilot adapter. Never comp_wkv."""
    T = B.T
    sites = tuple(s for s in B.block.SITES if s in a.sites.split(","))
    if set(sites) != set(a.sites.split(",")) or not {"wq_a", "wo_b"} <= set(sites):
        raise SystemExit(f"--sites {a.sites}: must be block.SITES names incl. wq_a and wo_b")
    if a.adapter:
        adir = Path(a.adapter)
        cfg = json.loads((adir / "adapter_config.json").read_text())
        asha = T.file_sha256(adir / "adapter.safetensors")
        if asha != cfg["adapter_sha256"]:
            raise SystemExit(f"adapter sha {asha} != adapter_config {cfg['adapter_sha256']}")
        if int(cfg["rank"]) != a.rank or float(cfg["alpha"]) != a.alpha:
            raise SystemExit(f"adapter rank/alpha {cfg['rank']}/{cfg['alpha']} != --rank/--alpha {a.rank}/{a.alpha}")
        lora = B.lora_from_file(adir / "adapter.safetensors", model, sites, False, label="--adapter")
        return lora, sites, {"adapter": str(adir), "adapter_sha256": asha, "synthetic": False}
    lora = T.init_lora(model.weights, model.layers, sites, a.rank, a.seed)
    g = np.random.default_rng(a.synth_seed)
    tens = T.lora_to_tensors(lora)
    for k in sorted(tens):
        if k.endswith("lora_b"):
            tens[k] = (a.synth_b_std * g.standard_normal(tens[k].shape)).astype(np.float32)
    lora = T.tensors_to_lora(tens, model.layers, sites)
    h = hashlib.sha256()
    for k in sorted(tens):
        h.update(k.encode() + np.ascontiguousarray(tens[k], np.float32).tobytes())
    return lora, sites, {"adapter": None, "synthetic": True, "init_seed": a.seed, "b_std": a.synth_b_std,
                         "b_seed": a.synth_seed, "tensors_sha256": h.hexdigest()}


def setup(a):
    """(B module, model, lora, scale, rows, fns, info) for the pilot config on the first N RT groups."""
    sys.path.insert(0, str(TREE / "tools"))
    import b20_r0_train as B
    T = B.T
    t0 = time.perf_counter()
    B.mx.set_cache_limit(int(a.mlx_cache_limit_gb) << 30)
    tier = B.require_tier_a()
    idx = T.index_entries(*[Path(r) for r in a.entries.split(",")])
    groups, dsha, strata = B.load_rt_groups(a.data, idx, a.row_cap)
    if dsha != a.data_sha:
        raise SystemExit(f"--data sha {dsha} != --data-sha {a.data_sha}")
    perm = np.random.default_rng(B.PREREG_RT["data_seed"]).permutation(len(groups))
    chunk = [groups[int(k)] for k in perm[:a.rows]]
    rows = [g[0] for g in chunk]
    if len(rows) != a.rows:
        raise SystemExit(f"{len(rows)} rows < --rows {a.rows}")
    model = B.build_model(a.pack)
    T.verify_training_entries(sorted({str(r["entry"]) for r in rows}), json.loads(Path(a.train_bindings).read_text()),
                              boundary=model.boundary)
    lora, sites, ainfo = pilot_lora(B, model, a)
    if model._comp_for(lora, 1.0) is not None:
        raise SystemExit("the pilot config has no comp_wkv")
    scale = float(a.alpha) / int(a.rank)
    fns = [B.sft_diff_scale(r["mask"]) for r in rows]
    info = {"tier": tier, "data_sha256": dsha, "strata": strata, "groups_total": len(groups),
            "perm_first": [int(k) for k in perm[:a.rows]], "group_ids": [g[0]["group"] for g in chunk],
            "row_ids": [r["i"] for r in rows], "tokens": [len(r["input_ids"]) - 1 for r in rows],
            "masked": [int(r["mask"].sum()) for r in rows], "sites": list(sites), "rank": a.rank, "alpha": a.alpha,
            "scale": scale, "comp_wkv": False, "lora_round": B.block.LORA_ROUND[0], **ainfo,
            "entries": [str(r["entry"]) for r in rows], "t_setup_s": time.perf_counter() - t0}
    return B, model, lora, scale, rows, fns, info


def prewarm(pack, layers):
    t0, n = time.perf_counter(), 0
    for L in layers:
        for name in (f"model-layer-{L}.safetensors", f"model-layer-{L:02d}.safetensors", f"model-trunk-{L}.safetensors"):
            p = Path(pack) / name
            if not p.exists():
                continue
            with open(p, "rb") as f:
                while True:
                    b = f.read(64 << 20)
                    if not b:
                        break
                    n += len(b)
    return {"bytes": n, "s": time.perf_counter() - t0}


def env_info():
    import platform
    import mlx.core as mx
    info = mx.device_info()
    return {"mlx": mx.__version__, "macos": platform.mac_ver()[0], "python": platform.python_version(),
            "device": {k: info.get(k) for k in ("device_name", "architecture", "memory_size",
                                                "max_recommended_working_set_size")},
            "MLX_METAL_GPU_ARCH": os.environ.get("MLX_METAL_GPU_ARCH"), "host": platform.node()}


_LOGP_DIR = [None]


def _logp_path(i):
    return Path(_LOGP_DIR[0]) / f"logp-{i}.npy"


def run_variant(B, model, lora, scale, rows, fns, name, flags):
    """Apply the variant's --fast-* flags, run the step's grads once (STATS / PROF / peak reset), collect per-row
    records; the flags are reset afterwards. Returns (record, acc)."""
    import mlx.core as mx
    block = B.block
    unknown = set(flags) - set(B.FAST_ARGS)
    if unknown:
        raise SystemExit(f"unknown flags {sorted(unknown)} (known {B.FAST_ARGS})")
    rpp = B.apply_fast(dict(flags), model)
    for k in list(block.STATS):
        block.STATS[k] = 0 if isinstance(block.STATS[k], int) else 0.0
    block.PROF.clear()
    mx.reset_peak_memory()
    per_row, hook_t = [], [0.0]

    def hook(i, r, gt, info):
        th = time.perf_counter()
        lp = np.asarray(info["logp"], np.float32)
        w = fns[i](None).astype(np.float64)
        per_row.append({"row": r["i"], "loss": float(-(lp.astype(np.float64) * w).sum()), "logp_sha": sha(lp),
                        "tensor_sha": {k: sha(v) for k, v in sorted(gt.items())},
                        "routes_sha": {str(L): sha(np.asarray(v)) for L, v in sorted(info.get("route_idx", {}).items())},
                        "flips": int(info["route_flips_recompute"]), "tokens": int(len(lp)),
                        "nonfinite": int(sum(int((~np.isfinite(v)).sum()) for v in gt.values())),
                        "zero_tensors": sorted(k for k, v in gt.items() if not np.any(v))})
        if _LOGP_DIR[0]:
            np.save(_logp_path(i), lp)
        hook_t[0] += time.perf_counter() - th
    try:
        t0 = time.perf_counter()
        acc, loss, toks, masked = B.step_grads(model, rows, fns, lora, scale, rpp, row_hook=hook)
        t_step = time.perf_counter() - t0 - hook_t[0]  # the hashing hook is instrumentation: not step time
        rec = {"variant": name, "flags": dict(flags), "rpp": rpp, "fast_state": dict(block.FAST),
               "spec_batch": bool(getattr(model, "fast_spec_batch", False)), "lora_round": block.LORA_ROUND[0],
               "t_step_s": t_step, "t_hook_s": hook_t[0], "loss_sum": loss, "loss_step": loss / len(rows),
               "tokens": toks, "masked": masked, "peak_gb": mx.get_peak_memory() / 1e9, "stats": dict(block.STATS),
               "prof": dict(block.PROF), "rows": per_row, "acc_sha": {k: sha(v) for k, v in sorted(acc.items())},
               "acc_nonfinite": int(sum(int((~np.isfinite(v)).sum()) for v in acc.values())),
               "acc_zero_tensors": sorted(k for k, v in acc.items() if not np.any(v))}
    finally:
        block.set_fast()
        model.fast_spec_batch = False
    return rec, acc


def compare_to_ref(rec, acc, ref_dir, out_dir):
    """Byte equality of every per-row hash, loss, log-prob and route vs the reference run; per-tensor rel-L2 of the
    folded grads and per-row log-prob max |d| (diagnostics for a FAIL)."""
    ref = json.loads((Path(ref_dir) / "result.json").read_text())["record"]
    racc = np.load(Path(ref_dir) / "acc.npz")
    rels = {k: rel_l2(racc[k], acc[k]) if k in racc.files else float("inf") for k in sorted(acc)}
    rows = []
    for i, (a, b) in enumerate(zip(ref["rows"], rec["rows"])):
        lp_r, lp_g = np.load(Path(ref_dir) / f"logp-{i}.npy"), np.load(Path(out_dir) / f"logp-{i}.npy")
        rows.append({"row": b["row"], "same_row": a["row"] == b["row"], "loss_ref": a["loss"], "loss": b["loss"],
                     "abs_dloss": abs(a["loss"] - b["loss"]), "loss_equal": a["loss"] == b["loss"],
                     "logp_equal": a["logp_sha"] == b["logp_sha"],
                     "logp_max_abs_diff": float(np.abs(lp_r.astype(np.float64) - lp_g.astype(np.float64)).max())
                     if lp_r.shape == lp_g.shape else float("inf"),
                     "tensors_differing": sorted(k for k in a["tensor_sha"] if a["tensor_sha"][k] != b["tensor_sha"].get(k)),
                     "routes_equal": a["routes_sha"] == b["routes_sha"]})
    same_mode = ref.get("lora_round") == rec.get("lora_round")
    byte_identical = (same_mode and len(ref["rows"]) == len(rec["rows"])
                      and all(r["same_row"] and r["loss_equal"] and r["logp_equal"] and not r["tensors_differing"]
                              and r["routes_equal"] for r in rows)
                      and ref["acc_sha"] == rec["acc_sha"])
    finite = [v for v in rels.values() if np.isfinite(v)]
    return {"ref_dir": str(ref_dir), "ref_variant": ref["variant"], "ref_lora_round": ref.get("lora_round"),
            "same_lora_round": same_mode, "byte_identical": bool(byte_identical), "rows": rows,
            "max_rel_l2": max(rels.values()) if rels else 0.0,
            "median_rel_l2": float(np.median(finite)) if finite else float("nan"),
            "worst_tensor": max(rels, key=rels.get) if rels else None,
            "n_tensors": len(rels), "n_tensors_differing": int(sum(1 for v in rels.values() if v != 0.0)),
            "routes_equal": all(r["routes_equal"] for r in rows),
            "max_abs_dloss": max(r["abs_dloss"] for r in rows) if rows else 0.0,
            "max_rel_dloss": max(r["abs_dloss"] / max(abs(r["loss_ref"]), 1e-30) for r in rows) if rows else 0.0}


def save(out, rec, acc, env, info):
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "acc.npz", **acc)
    tmp = out / "result.json.tmp"
    tmp.write_text(json.dumps({"env": env, "setup": info, "record": rec,
                               "tool_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                               "time": time.strftime("%F %T")}, indent=1, default=str))
    os.replace(tmp, out / "result.json")


def cmd_run(a):
    out = Path(a.out_dir) / a.variant
    if (out / "result.json").exists():
        raise SystemExit(f"{out}/result.json exists (never overwritten)")
    out.mkdir(parents=True, exist_ok=True)
    Guard(out, a.deadline_s, a.abort_file)
    flags = json.loads(a.flags) if a.flags else VARIANTS["off" if a.variant.startswith("off") or a.variant in INFO_ITEMS
                                                         else a.variant]
    _LOGP_DIR[0] = str(out)
    sys.path.insert(0, str(TREE / "src"))
    from exl3_mlx import block
    block.set_lora_round(a.lora_round)
    try:
        B, model, lora, scale, rows, fns, info = setup(a)
        if a.prewarm:
            info["prewarm"] = prewarm(a.pack, [20] + list(model.layers))
        rec, acc = run_variant(B, model, lora, scale, rows, fns, a.variant, flags)
    finally:
        block.set_lora_round()
    if a.ref_dir:
        rec["vs_ref"] = compare_to_ref(rec, acc, a.ref_dir, out)
    save(out, rec, acc, env_info(), info)
    print(f"{a.variant}: {rec['t_step_s']:.1f} s, peak {rec['peak_gb']:.1f} GB, lora_round {rec['lora_round']}"
          + (f", byte-identical {rec['vs_ref']['byte_identical']}, max rel-L2 {rec['vs_ref']['max_rel_l2']:.3g}, "
             f"max |dloss| {rec['vs_ref']['max_abs_dloss']:.3g}" if a.ref_dir else ""), flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ compare (CPU only)
def load_result(d):
    p = Path(d) / "result.json"
    return json.loads(p.read_text())["record"] if p.exists() else None


def verdicts(dirs):
    """dirs: {variant: dir} incl. off_a (reference) and off_b (OFF vs OFF). Returns {det, items, info, ok}; ok = OFF
    vs OFF byte-identical AND combined PASS."""
    ref = load_result(dirs["off_a"]) if "off_a" in dirs else None
    det_rec = load_result(dirs["off_b"]) if "off_b" in dirs else None
    out = {"det": None, "items": {}, "info": {}, "ok": False}
    if ref is None:
        return out
    base_t = det_rec["t_step_s"] if det_rec else ref["t_step_s"]
    det_ok = False
    if det_rec and "vs_ref" in det_rec:
        v = det_rec["vs_ref"]
        det_ok = bool(v["byte_identical"])
        out["det"] = {"byte_identical": det_ok, "max_rel_l2": v["max_rel_l2"], "max_abs_dloss": v["max_abs_dloss"],
                      "routes_equal": v["routes_equal"], "t_off_a": ref["t_step_s"], "t_off_b": det_rec["t_step_s"],
                      "peak_off_gb": max(ref["peak_gb"], det_rec["peak_gb"]), "lora_round": ref.get("lora_round")}
    for name in ITEMS + INFO_ITEMS:
        rec = load_result(dirs[name]) if name in dirs else None
        if rec is None or "vs_ref" not in rec:
            continue
        v = rec["vs_ref"]
        item = {"t_step_s": rec["t_step_s"], "speedup": base_t / rec["t_step_s"] if rec["t_step_s"] > 0 else float("nan"),
                "peak_gb": rec["peak_gb"], "byte_identical": v["byte_identical"], "max_rel_l2": v["max_rel_l2"],
                "worst_tensor": v["worst_tensor"], "max_abs_dloss": v["max_abs_dloss"],
                "max_rel_dloss": v["max_rel_dloss"], "routes_equal": v["routes_equal"],
                "n_tensors_differing": v["n_tensors_differing"], "n_tensors": v["n_tensors"],
                "nonfinite": rec["acc_nonfinite"], "zero_tensors": len(rec.get("acc_zero_tensors", [])),
                "flags": rec["flags"], "lora_round": rec.get("lora_round")}
        if name in INFO_ITEMS:
            out["info"][name] = item
            continue
        if not v.get("same_lora_round", True):
            item["verdict"] = "FAIL (reference has another --lora-round)"
        elif v["byte_identical"] and det_rec is not None and det_ok:
            item["verdict"] = "PASS"
        elif v["byte_identical"]:
            item["verdict"] = "FAIL-NONDETERMINISTIC" if det_rec is not None else "UNDECIDED (OFF vs OFF not run)"
        else:
            item["verdict"] = "FAIL" + ("-NONDETERMINISTIC" if det_rec is not None and not det_ok else "")
        out["items"][name] = item
    out["ok"] = bool(det_ok and out["items"].get("combined", {}).get("verdict") == "PASS")
    return out


def marker_text(dirs, extra=None, tried=()):
    res = verdicts(dirs)
    tried = set(tried)
    L = [f"RT_FASTPATH {time.strftime('%F %T')} (repair pilot config: wq_a/wq_b/wo_b r16 a32, no shexp, no comp_wkv, "
         f"sft_full; one step on real rows; nothing adopted by this marker)"]
    d = res["det"]
    if d is None:
        L.append("OFF vs OFF: " + ("ERROR/ABORTED (no result.json)" if "off_b" in tried else "not measured"))
    else:
        L.append(f"OFF vs OFF ({d['lora_round']} rounding): {'byte-identical' if d['byte_identical'] else 'NOT byte-identical'}"
                 f" (max rel-L2 {d['max_rel_l2']:.3g}, max |dloss| {d['max_abs_dloss']:.3g}); t_off {d['t_off_a']:.1f} s /"
                 f" {d['t_off_b']:.1f} s; peak {d['peak_off_gb']:.1f} GB")
    for name in ITEMS:
        it = res["items"].get(name)
        if it is None:
            if name in tried:
                L.append(f"  {name:13s} ERROR/ABORTED (no result.json; see the driver log)")
            continue
        L.append(f"  {name:13s} {it['verdict']:11s} x{it['speedup']:.3f} ({it['t_step_s']:.1f} s/step, peak "
                 f"{it['peak_gb']:.1f} GB) non-finite {it['nonfinite']}, all-zero grad tensors {it['zero_tensors']}"
                 + ("" if it["byte_identical"] else f"; max rel-L2 {it['max_rel_l2']:.3g} ({it['worst_tensor']}), "
                    f"max |dloss| {it['max_abs_dloss']:.3g}, routes {'equal' if it['routes_equal'] else 'DIFFER'}")
                 + (f"; flags {json.dumps(it['flags'], sort_keys=True)}" if name == "combined" else ""))
    for name in INFO_ITEMS:
        it = res["info"].get(name)
        if it is None:
            continue
        L.append(f"  {name:13s} INFO        same step in {it['lora_round']} rounding: max |dloss| {it['max_abs_dloss']:.3g}"
                 f" (rel {it['max_rel_dloss']:.3g}), grad max rel-L2 {it['max_rel_l2']:.3g}, routes "
                 f"{'equal' if it['routes_equal'] else 'DIFFER'}, {it['t_step_s']:.1f} s")
    L.append(f"verdict: {'PASS (OFF vs OFF and combined byte-identical)' if res['ok'] else 'NOT PASSED'}")
    if extra:
        L.extend(extra)
    return "\n".join(L) + "\n", res


def cmd_compare(a):
    root = Path(a.results)
    dirs = {p.name: p for p in root.iterdir() if (p / "result.json").exists()} if root.is_dir() else {}
    tried = [p.name for p in root.iterdir() if p.is_dir()] if root.is_dir() else []
    text, res = marker_text(dirs, list(a.note or []), tried)
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(res, indent=1, default=str))
    if a.marker:
        tmp = Path(a.marker + ".tmp")
        tmp.write_text(text)
        os.replace(tmp, a.marker)
    sys.stdout.write(text)
    return 0 if res["ok"] else 3


def parse(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    common_args(r)
    r.add_argument("--variant", required=True)
    r.add_argument("--flags", default=None, help="JSON --fast-* flags (default: VARIANTS[variant])")
    r.add_argument("--ref-dir", default=None)
    r.add_argument("--lora-round", choices=("trainer", "sushi"), default="sushi")
    c = sub.add_parser("compare")
    c.add_argument("--results", required=True, help="dir holding one sub-dir per variant (off_a, off_b, combined, ...)")
    c.add_argument("--marker", default=None)
    c.add_argument("--json-out", default=None)
    c.add_argument("--note", action="append")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse(argv)
    if a.cmd == "run":
        known = a.variant.startswith("off") or a.variant in VARIANTS or a.variant in INFO_ITEMS
        if a.flags is None and not known:
            raise SystemExit(f"unknown variant {a.variant} (known {sorted(VARIANTS) + list(INFO_ITEMS)}) and no --flags")
        return cmd_run(a)
    return cmd_compare(a)


if __name__ == "__main__":
    sys.exit(main())
