#!/usr/bin/env python3
"""b20fast: ONE B20 training step's gradient computation on 4 real rows, per speedup variant, and the exactness /
speed comparison against the default path (kforge B20 fast-path task; nothing here is adopted by itself).

  run      (GPU, M5, under tools/with_gpu_lock.sh; one variant per process):
           MLX_METAL_GPU_ARCH=applegpu_g16s tools/with_gpu_lock.sh b20fast-<v> -- python tools/b20_fastpath_check.py run \
               --pack <view> --entries <root[,root]> --data <b20-pilot.rows.jsonl> --data-sha <sha> \
               --adapter <pilot>/ckpt/step-000016/adapter --train-bindings <json> --ddiff-probe <ddiff_probe.py> \
               --variant <name> --out-dir <dir> [--ref-dir <dir of the OFF run>] [--abort-file F] [--deadline-s 1140]
  compare  (CPU, numpy + json only; reads the small result.json files): PASS / FAIL + speedup per item, the precision
           variant's speedup and deviation (NOT ADOPTED) -> a text block (the B20_FASTPATH marker body).

The step is the trainer's: b20_r0_train.step_grads (rows_grads over sub-batches of rows-per-pass 2, comp_wkv on, the
per-row grads folded in row order) on the positives of the first 4 groups of the pilot data in the pre-registered
data-seed-1031 permutation (= the pilot's step 1), with the pilot's step-16 adapter (non-zero B) loaded exactly as the
trainer's --init path. Per variant: per-row loss, per-row sha256 of every LoRA gradient tensor (incl. comp_wkv at L20)
and of the log-probs, per-row route indices (sha per layer), the step's folded gradient (acc.npz, fp32) and timing
(s, PROF segments, STATS, evals, MLX peak). With --ref-dir the run compares itself to the reference run's files
(byte equality of every per-row hash, loss, routes; per-tensor relative L2 of the folded grads).
PASS iff byte-identical to OFF; if OFF vs OFF itself is not byte-identical (MLX non-determinism), PASS-SPREAD iff the
item's deviation is within the OFF-vs-OFF spread (max per-tensor rel-L2 and max per-row |d loss|) with equal routes.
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

# variant name -> flags. fast_* = b20_r0_train --fast-* (exact candidates); gemm_dtype = the precision variant (NOT exact).
VARIANTS = {
    "off": {},
    "rpp4": {"fast_rpp": 4},
    "prefetch": {"fast_prefetch": 4},
    "lazy_decode": {"fast_lazy_decode": True},
    "expert_f32": {"fast_expert_f32": True},
    "group_rows": {"fast_group_rows": True},
    "spec_batch": {"fast_spec_batch": True},
    "compile": {"fast_compile": True},
    "expert_cache": {"fast_expert_cache_gb": 24.0},
    "prec_fp16": {"gemm_dtype": "float16"},
    "prec_bf16": {"gemm_dtype": "bfloat16"},
}
EXACT_ITEMS = ("rpp4", "prefetch", "lazy_decode", "expert_f32", "group_rows", "spec_batch", "compile", "expert_cache",
               "combined")
PRECISION_ITEMS = ("prec_fp16", "prec_bf16")
ITEM_LABEL = {"rpp4": "(c) rows-per-pass 4", "prefetch": "(a) prefetch expert reads (thread)",
              "lazy_decode": "(a) lazy decode (no per-expert sync)", "expert_f32": "(a) decode experts to fp32 once/pass",
              "group_rows": "(b) one GEMM per expert over all rows", "spec_batch": "(a) L20 spec layer per sub-batch",
              "compile": "(d) mx.compile swiglu core", "expert_cache": "(a) decoded-expert LRU cache 24 GB",
              "combined": "all PASS items together (flags in its result.json)",
              "prec_fp16": "fp16 GEMM inputs (fp32 accum)", "prec_bf16": "bf16 GEMM inputs (fp32 accum)"}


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
    thread sits in MLX) and a soft abort (the driver touches --abort-file when the host is wanted by anything else: the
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
    for f in ("--pack", "--entries", "--data", "--data-sha", "--adapter", "--train-bindings", "--out-dir"):
        ap.add_argument(f, required=True)
    ap.add_argument("--ddiff-probe", default=None)
    ap.add_argument("--row-cap", type=int, default=8192)
    ap.add_argument("--groups", type=int, default=4, help="first N groups of the permutation (the pilot's step 1)")
    ap.add_argument("--trim-tail", action="store_true", help="forward the trimmed positives (b20_r0_train.trim_row)")
    ap.add_argument("--mlx-cache-limit-gb", type=float, default=8)
    ap.add_argument("--abort-file", default=None)
    ap.add_argument("--deadline-s", type=float, default=1140.0, help="hard self-deadline (seconds from start)")
    ap.add_argument("--prewarm", action="store_true", help="read layers 20-39's expert bank files once (page cache)")


def setup(a):
    """(B module, model, lora, scale, rows, fns, info): the first `groups` positives of the permutation, the adapter
    loaded as the trainer's --init path, entries verified against the binding list."""
    sys.path.insert(0, str(TREE / "tools"))
    import b20_r0_train as B
    T = B.T
    t0 = time.perf_counter()
    dd = B.load_ddiff(a.ddiff_probe or B.DDIFF_DEFAULT)
    B.mx.set_cache_limit(int(a.mlx_cache_limit_gb) << 30)
    tier = B.require_tier_a()
    idx = T.index_entries(*[Path(r) for r in a.entries.split(",")])
    groups, dsha, strata = B.load_b20_groups(a.data, idx, a.row_cap, dd, missing_ok=True)
    if dsha != a.data_sha:
        raise SystemExit(f"--data sha {dsha} != --data-sha {a.data_sha}")
    perm = np.random.default_rng(B.PREREG["data_seed"]).permutation(len(groups))
    chunk = [groups[int(k)] for k in perm[:a.groups]]
    rows = [g[0] for g in chunk]  # positives only (the trainer never forwards a negative)
    if any(r["entry"] is None for r in rows):
        raise SystemExit(f"rows without an entry here: {[r['i'] for r in rows if r['entry'] is None]}")
    model = B.build_model(a.pack)
    T.verify_training_entries(sorted({str(r["entry"]) for r in rows}), json.loads(Path(a.train_bindings).read_text()),
                              boundary=model.boundary)
    adir = Path(a.adapter)
    cfg = json.loads((adir / "adapter_config.json").read_text())
    asha = T.file_sha256(adir / "adapter.safetensors")
    if asha != cfg["adapter_sha256"]:
        raise SystemExit(f"adapter sha {asha} != adapter_config {cfg['adapter_sha256']}")
    comp = bool(cfg.get("comp_wkv_layers"))
    lora = B.lora_from_file(adir / "adapter.safetensors", model, B.model_sites(), comp, label="--adapter")
    scale = float(cfg["alpha"]) / int(cfg["rank"])
    if a.trim_tail:
        rows = [B.trim_row(r)[0] for r in rows]
    fns = [B.sft_diff_scale(r["mask"]) for r in rows]
    info = {"tier": tier, "data_sha256": dsha, "strata": strata, "groups_total": len(groups),
            "perm_first": [int(k) for k in perm[:a.groups]], "group_ids": [g[0]["group"] for g in chunk],
            "row_ids": [r["i"] for r in rows], "tokens": [len(r["input_ids"]) - 1 for r in rows],
            "masked": [int(r["mask"].sum()) for r in rows], "trim_tail": bool(a.trim_tail), "adapter": str(adir),
            "adapter_sha256": asha, "comp_wkv_layers": cfg.get("comp_wkv_layers", []), "scale": scale,
            "entries": [str(r["entry"]) for r in rows], "t_setup_s": time.perf_counter() - t0}
    return B, model, lora, scale, rows, fns, info


def prewarm(pack, layers):
    t0, n = time.perf_counter(), 0
    for L in layers:
        p = Path(pack) / f"model-layer-{L}.safetensors"
        if not p.exists():
            p = Path(pack) / f"model-layer-{L:02d}.safetensors"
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


def run_variant(B, model, lora, scale, rows, fns, name, flags, probe=False):
    """Apply the variant's flags, run the step's grads once (STATS / PROF / peak reset), collect the per-row records.
    Returns (record, acc)."""
    import mlx.core as mx
    block = B.block
    fast = {k: v for k, v in flags.items() if k.startswith("fast_")}
    rpp = B.apply_fast(fast, model)
    if flags.get("gemm_dtype"):
        block.set_fast(**dict(block.FAST, gemm_dtype=flags["gemm_dtype"]))
    for k in list(block.STATS):
        block.STATS[k] = 0 if isinstance(block.STATS[k], int) else 0.0
    block.PROF.clear()
    block.probe(bool(probe))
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
                        "nonfinite": int(sum(int((~np.isfinite(v)).sum()) for v in gt.values()))})
        np.save(_tmp_logp_path(i), lp)
        hook_t[0] += time.perf_counter() - th
    t0 = time.perf_counter()
    acc, loss, toks, masked = B.step_grads(model, rows, fns, lora, scale, rpp, row_hook=hook)
    t_step = time.perf_counter() - t0 - hook_t[0]  # the hashing hook is instrumentation: not step time
    log = block.PROBE_LOG
    block.probe(False)
    rec = {"variant": name, "flags": flags, "rpp": rpp, "fast_state": dict(block.FAST),
           "spec_batch": bool(getattr(model, "fast_spec_batch", False)), "t_step_s": t_step, "t_hook_s": hook_t[0],
           "loss_sum": loss, "loss_step": loss / len(rows), "tokens": toks, "masked": masked,
           "peak_gb": mx.get_peak_memory() / 1e9, "stats": dict(block.STATS), "prof": dict(block.PROF),
           "rows": per_row, "acc_sha": {k: sha(v) for k, v in sorted(acc.items())},
           "acc_nonfinite": int(sum(int((~np.isfinite(v)).sum()) for v in acc.values()))}
    if log is not None:
        rec["probe"] = [list(k) + v for k, v in sorted(log.items(), key=lambda kv: -kv[1][1])]
    block.set_fast()
    model.fast_spec_batch = False
    return rec, acc


_LOGP_DIR = [None]


def _tmp_logp_path(i):
    return Path(_LOGP_DIR[0]) / f"logp-{i}.npy"


def compare_to_ref(rec, acc, ref_dir, out_dir):
    """Byte equality of every per-row hash, loss and route vs the reference run; per-tensor rel-L2 of the folded grads
    and per-row log-prob max |d|."""
    ref = json.loads((Path(ref_dir) / "result.json").read_text())["record"]
    racc = np.load(Path(ref_dir) / "acc.npz")
    rels = {k: rel_l2(racc[k], acc[k]) for k in sorted(acc)}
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
    comp = {k: v for k, v in rels.items() if ".compressor." in k}
    byte_identical = (len(ref["rows"]) == len(rec["rows"]) and all(r["same_row"] and r["loss_equal"] and r["logp_equal"]
                                                                  and not r["tensors_differing"] and r["routes_equal"]
                                                                  for r in rows)
                      and ref["acc_sha"] == rec["acc_sha"])
    finite = [v for v in rels.values() if np.isfinite(v)]
    return {"ref_dir": str(ref_dir), "ref_variant": ref["variant"], "byte_identical": bool(byte_identical),
            "rows": rows, "max_rel_l2": max(rels.values()) if rels else 0.0,
            "median_rel_l2": float(np.median(finite)) if finite else float("nan"),
            "worst_tensor": max(rels, key=rels.get) if rels else None, "comp_wkv_rel_l2": comp,
            "n_tensors": len(rels), "n_tensors_differing": int(sum(1 for v in rels.values() if v != 0.0)),
            "rel_l2": rels, "routes_equal": all(r["routes_equal"] for r in rows),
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
    flags = json.loads(a.flags) if a.flags else VARIANTS[a.variant]
    _LOGP_DIR[0] = str(out)
    B, model, lora, scale, rows, fns, info = setup(a)
    if a.prewarm:
        info["prewarm"] = prewarm(a.pack, [20] + list(model.layers))
    rec, acc = run_variant(B, model, lora, scale, rows, fns, a.variant, flags)
    if a.ref_dir:
        rec["vs_ref"] = compare_to_ref(rec, acc, a.ref_dir, out)
    save(out, rec, acc, env_info(), info)
    print(f"{a.variant}: {rec['t_step_s']:.1f} s, peak {rec['peak_gb']:.1f} GB"
          + (f", byte-identical {rec['vs_ref']['byte_identical']}, max rel-L2 {rec['vs_ref']['max_rel_l2']:.3g}"
             if a.ref_dir else ""), flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ compare (CPU only)
def load_result(d):
    p = Path(d) / "result.json"
    return json.loads(p.read_text())["record"] if p.exists() else None


def verdicts(dirs):
    """dirs: {variant: dir}. Needs 'off' (reference, the profile run) and ideally 'off_b' (OFF vs OFF determinism).
    Returns {det, items {name: {...}}, precision {name: {...}}}."""
    ref = load_result(dirs["off"]) if "off" in dirs else None
    det_rec = load_result(dirs["off_b"]) if "off_b" in dirs else None
    out = {"det": None, "items": {}, "precision": {}}
    if ref is None:
        return out
    base_t = det_rec["t_step_s"] if det_rec else ref["t_step_s"]
    spread = None
    if det_rec and "vs_ref" in det_rec:
        v = det_rec["vs_ref"]
        out["det"] = {"byte_identical": v["byte_identical"], "max_rel_l2": v["max_rel_l2"],
                      "max_abs_dloss": v["max_abs_dloss"], "routes_equal": v["routes_equal"],
                      "t_off_a": ref["t_step_s"], "t_off_b": det_rec["t_step_s"]}
        if not v["byte_identical"]:
            spread = (v["max_rel_l2"], v["max_abs_dloss"])
    for name in EXACT_ITEMS + PRECISION_ITEMS:
        rec = load_result(dirs[name]) if name in dirs else None
        if rec is None or "vs_ref" not in rec:
            continue
        v = rec["vs_ref"]
        sp = base_t / rec["t_step_s"] if rec["t_step_s"] > 0 else float("nan")
        item = {"label": ITEM_LABEL.get(name, name), "t_step_s": rec["t_step_s"], "speedup": sp,
                "peak_gb": rec["peak_gb"], "byte_identical": v["byte_identical"], "max_rel_l2": v["max_rel_l2"],
                "median_rel_l2": v["median_rel_l2"], "worst_tensor": v["worst_tensor"],
                "comp_wkv_rel_l2": v["comp_wkv_rel_l2"], "max_abs_dloss": v["max_abs_dloss"],
                "max_rel_dloss": v["max_rel_dloss"], "routes_equal": v["routes_equal"],
                "n_tensors_differing": v["n_tensors_differing"], "n_tensors": v["n_tensors"],
                "nonfinite": rec["acc_nonfinite"]}
        if name in PRECISION_ITEMS:
            item["verdict"] = "NOT ADOPTED (precision variant)"
            out["precision"][name] = item
            continue
        if v["byte_identical"]:
            item["verdict"] = "PASS"
        elif out["det"] is None:
            item["verdict"] = "FAIL (not byte-identical; OFF-vs-OFF determinism unmeasured)"
        elif spread is not None and v["routes_equal"] and v["max_rel_l2"] <= spread[0] and v["max_abs_dloss"] <= spread[1]:
            item["verdict"] = "PASS-SPREAD (within the OFF-vs-OFF spread; MLX itself is not deterministic)"
        else:
            item["verdict"] = "FAIL (not byte-identical" + ("; OFF vs OFF is byte-identical)" if spread is None
                                                            else "; outside the OFF-vs-OFF spread)")
        out["items"][name] = item
    return out


def marker_text(dirs, extra=None, tried=()):
    """tried: variant names whose job ran (a sub-dir exists) - without a result.json they print as ERROR/ABORTED."""
    res = verdicts(dirs)
    tried = set(tried)

    def missing(name):
        if name in tried:
            return f"  {name:13s} ERROR/ABORTED (no result.json; see the driver log) {ITEM_LABEL[name]}"
        return f"  {name:13s} {ITEM_LABEL[name]}: not run"
    L = [f"B20_FASTPATH {time.strftime('%F %T')} (b20fast; 4 real rows = pilot step 1 positives, pilot step-16 "
         f"adapter, comp_wkv on, M5; nothing adopted)"]
    d = res["det"]
    if d is None:
        L.append("OFF vs OFF determinism: " + ("ERROR/ABORTED (no result.json)" if "off_b" in tried else "not measured"))
    else:
        L.append(f"OFF vs OFF: {'byte-identical' if d['byte_identical'] else 'NOT byte-identical'} (max rel-L2 "
                 f"{d['max_rel_l2']:.3g}, max |dloss| {d['max_abs_dloss']:.3g}); t_off {d['t_off_a']:.1f} s (profiled) / "
                 f"{d['t_off_b']:.1f} s (baseline)")
    for name in EXACT_ITEMS:
        it = res["items"].get(name)
        if it is None:
            L.append(missing(name))
            continue
        L.append(f"  {name:13s} {it['verdict'].split(' (')[0]:11s} speedup x{it['speedup']:.3f} ({it['t_step_s']:.1f} s, "
                 f"peak {it['peak_gb']:.1f} GB) {it['label']}"
                 + ("" if it["byte_identical"] else f"; max rel-L2 {it['max_rel_l2']:.3g} ({it['worst_tensor']}), "
                    f"max |dloss| {it['max_abs_dloss']:.3g}, routes {'equal' if it['routes_equal'] else 'DIFFER'}"))
    for name in PRECISION_ITEMS:
        it = res["precision"].get(name)
        if it is None:
            L.append(missing(name))
            continue
        cw = max(it["comp_wkv_rel_l2"].values()) if it["comp_wkv_rel_l2"] else float("nan")
        L.append(f"  {name:13s} NOT ADOPTED speedup x{it['speedup']:.3f} ({it['t_step_s']:.1f} s) {it['label']}; "
                 f"grad rel-L2 per tensor median {it['median_rel_l2']:.3g} max {it['max_rel_l2']:.3g} "
                 f"({it['worst_tensor']}), comp_wkv {cw:.3g}; loss max rel diff {it['max_rel_dloss']:.3g}; routes "
                 f"{'equal' if it['routes_equal'] else 'DIFFER'}; non-finite {it['nonfinite']}")
    if extra:
        L.extend(extra)
    return "\n".join(L) + "\n", res


def cmd_compare(a):
    root = Path(a.results)
    dirs = {p.name: p for p in root.iterdir() if (p / "result.json").exists()} if root.is_dir() else {}
    if "off_a" in dirs and "off" not in dirs:
        dirs["off"] = dirs["off_a"]
    extra = [x for x in (a.note or [])]
    tried = [p.name for p in root.iterdir() if p.is_dir()] if root.is_dir() else []
    text, res = marker_text(dirs, extra, tried)
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(res, indent=1, default=str))
    if a.marker:
        tmp = Path(a.marker + ".tmp")
        tmp.write_text(text)
        os.replace(tmp, a.marker)
    sys.stdout.write(text)
    return 0


def cmd_passflags(a):
    """JSON union of the flags of every exact item that PASSed (byte-identical or within the spread); {} if < 2."""
    root = Path(a.results)
    dirs = {p.name: p for p in root.iterdir() if (p / "result.json").exists()} if root.is_dir() else {}
    if "off_a" in dirs:
        dirs["off"] = dirs["off_a"]
    res = verdicts(dirs)
    ok = [n for n, it in res["items"].items() if it["verdict"].startswith("PASS")]
    flags = {}
    for n in ok:
        if n in VARIANTS:
            flags.update(VARIANTS[n])
    sys.stdout.write(json.dumps(flags if len(ok) >= 2 else {}) + "\n")
    return 0


def parse(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    common_args(r)
    r.add_argument("--variant", required=True)
    r.add_argument("--flags", default=None, help="JSON flags (default: VARIANTS[variant])")
    r.add_argument("--ref-dir", default=None)
    c = sub.add_parser("compare")
    c.add_argument("--results", required=True, help="dir holding one sub-dir per variant (off_a, off_b, rpp4, ...)")
    c.add_argument("--marker", default=None)
    c.add_argument("--json-out", default=None)
    c.add_argument("--note", action="append")
    pf = sub.add_parser("passflags")
    pf.add_argument("--results", required=True)
    return ap.parse_args(argv)


def main(argv=None):
    a = parse(argv)
    if a.cmd == "run":
        if a.flags is None and a.variant not in VARIANTS and not a.variant.startswith("off"):
            raise SystemExit(f"unknown variant {a.variant} (known {sorted(VARIANTS)}) and no --flags")
        if a.flags is None and a.variant.startswith("off"):
            a.flags = "{}"
        return cmd_run(a)
    if a.cmd == "passflags":
        return cmd_passflags(a)
    return cmd_compare(a)


if __name__ == "__main__":
    sys.exit(main())
