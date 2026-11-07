#!/usr/bin/env python3
"""b20fast profile of ONE B20 training step (M5; the Studio is not representative), exactly as the trainer computes it:
b20_r0_train.step_grads (rows_grads in sub-batches of rows-per-pass 2, comp_wkv on, per-row grads folded in row order)
on the positives of the pilot data's first 4 groups in the pre-registered permutation, with the pilot's step-16 adapter.
Every flag OFF; block.PROF / STATS reset before the step; the GEMM probe on (records dtypes / shapes only, never
evaluates). This run is also the OFF reference ("off_a") of tools/b20_fastpath_check.py.

  MLX_METAL_GPU_ARCH=applegpu_g16s tools/with_gpu_lock.sh b20fast-profile -- python tools/b20_profile_step.py \
      --pack <view> --entries <roots> --data <b20-pilot.rows.jsonl> --data-sha <sha> --adapter <step-16 adapter> \
      --train-bindings <json> --ddiff-probe <ddiff_probe.py> --out-dir <dir> [--abort-file F] [--prewarm]

After the step (same process): micro-benchmarks on this GPU - (1) the GEMM input dtypes seen by the probe and the
numerical precision of the fp32 GEMM vs float64 (genuine fp32 or not), (2) fp32 (as the trainer: fp16 M cast per
call) vs fp32-resident vs fp16 / bf16 inputs for the step's dominant GEMM shapes, (3) the cost of one eval round trip,
(4) an ATTRIBUTED (isolated replay) estimate of the step's GEMM time by kind: per probe group (kind, K, N, inside a
VJP or not) its call count x the timed stq_base / LoRA product (forward, or forward + backward for VJP calls) at the
group's mean rows per call. Writes <out-dir>/off_a/{result.json, acc.npz, profile.json, profile.txt}; profile.txt is
the B20_PROFILE marker body.
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import b20_fastpath_check as FC  # noqa: E402

T_START = time.perf_counter()


def _timed(fn, reps=5, warmup=1):
    import mlx.core as mx
    for _ in range(warmup):
        mx.eval(fn())
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        mx.eval(fn())
        ts.append(time.perf_counter() - t)
    return statistics.median(ts)


def _batch(m, k, n):
    return int(min(64, max(1, 4e9 / max(1.0, 2.0 * m * k * n))))


def bench_stq(m, k, n, vjp, dtype_m="float16"):
    """Seconds per stq_base call at [m, k] @ [k, n] (fp32 x, fp16 decoded M: the trainer's path), forward or
    forward + backward (VJP w.r.t. x)."""
    import mlx.core as mx
    from exl3_mlx.stq_linear import stq_base
    r = _batch(m, k, n)
    g = np.random.default_rng(0)
    xs = [mx.array(g.standard_normal((m, k)).astype(np.float32)).astype(mx.bfloat16) for _ in range(min(r, 4))]
    w = mx.array((0.02 * g.standard_normal((k, n))).astype(np.float32)).astype(getattr(mx, dtype_m))
    su, sv = mx.ones(k), mx.ones(n)
    cot = mx.ones((m, n), dtype=mx.float32)
    mx.eval(xs, w)
    if vjp:
        f = lambda: [mx.vjp(lambda z: stq_base(z.astype(mx.float32), w, su, sv), [xs[i % len(xs)]], [cot])[1][0]
                     for i in range(r)]
    else:
        f = lambda: [stq_base(xs[i % len(xs)].astype(mx.float32), w, su, sv) for i in range(r)]
    return _timed(f) / r


def bench_lora(m, k, n, vjp):
    """Seconds per one LoRA GEMM [m, k] @ [k, n] fp32 (x@a or xa@b), forward or forward + backward (w.r.t. both)."""
    import mlx.core as mx
    r = _batch(m, k, n)
    g = np.random.default_rng(1)
    x = mx.array(g.standard_normal((m, k)).astype(np.float32))
    a = mx.array((0.02 * g.standard_normal((k, n))).astype(np.float32))
    cot = mx.ones((m, n), dtype=mx.float32)
    mx.eval(x, a)
    if vjp:
        f = lambda: [t for _ in range(r) for t in mx.vjp(lambda u, v: u @ v, [x, a], [cot])[1]]
    else:
        f = lambda: [x @ a for _ in range(r)]
    return _timed(f) / r


def bench_gemm_dtypes(m, k, n):
    """GEMM only (no Hadamard) at [m, k] @ [k, n]: fp32 resident, fp32 with the per-call fp16->fp32 cast (the trainer),
    fp16 x fp16 and bf16 x bf16 (MLX: fp32 accumulation inside, output rounded to the input dtype)."""
    import mlx.core as mx
    r = _batch(m, k, n)
    g = np.random.default_rng(2)
    x32 = mx.array(g.standard_normal((m, k)).astype(np.float32))
    w16 = mx.array((0.02 * g.standard_normal((k, n))).astype(np.float16))
    w32, wb = w16.astype(mx.float32), w16.astype(mx.bfloat16)
    x16, xb = x32.astype(mx.float16), x32.astype(mx.bfloat16)
    mx.eval(x32, w16, w32, wb, x16, xb)
    out = {"fp32_resident": _timed(lambda: [x32 @ w32 for _ in range(r)]) / r,
           "fp32_cast_per_call": _timed(lambda: [x32 @ w16.astype(mx.float32) for _ in range(r)]) / r,
           "fp16": _timed(lambda: [x16 @ w16 for _ in range(r)]) / r,
           "bf16": _timed(lambda: [xb @ wb for _ in range(r)]) / r}
    ref = np.asarray(x32, np.float64) @ np.asarray(w32, np.float64)
    den = float(np.abs(ref).max())
    out["rel_err_vs_f64"] = {"fp32": float(np.abs(np.array(x32 @ w32, np.float64) - ref).max()) / den,
                             "fp16": float(np.abs(np.array((x16 @ w16).astype(mx.float32), np.float64) - ref).max()) / den,
                             "bf16": float(np.abs(np.array((xb @ wb).astype(mx.float32), np.float64) - ref).max()) / den}
    out["speedup_fp16_vs_trainer"] = out["fp32_cast_per_call"] / out["fp16"]
    out["speedup_bf16_vs_trainer"] = out["fp32_cast_per_call"] / out["bf16"]
    out["speedup_fp32_resident_vs_trainer"] = out["fp32_cast_per_call"] / out["fp32_resident"]
    return out


def eval_cost(n=300):
    import mlx.core as mx
    a = mx.array(1.0)
    mx.eval(a + 1)
    t = time.perf_counter()
    for _ in range(n):
        a = a + 1
        mx.eval(a)
    return (time.perf_counter() - t) / n


def attribute(probe, budget_s=240.0):
    """Group the probe log by (kind, K, N, vjp); time one representative call each; estimate calls x time."""
    groups = {}
    for kind, k, n, xd, wd, vjp, _mb, calls, rows in probe:
        g = groups.setdefault((kind, k, n, bool(vjp)), {"calls": 0, "rows": 0, "dtypes": set()})
        g["calls"] += calls
        g["rows"] += rows
        g["dtypes"].add(f"{xd.split('.')[-1]}x{wd.split('.')[-1]}")
    out, t0 = [], time.perf_counter()
    for (kind, k, n, vjp), g in sorted(groups.items(), key=lambda kv: -kv[1]["rows"] * kv[0][1] * kv[0][2]):
        m = max(1, int(round(g["rows"] / g["calls"])))
        rec = {"kind": kind, "K": k, "N": n, "vjp": vjp, "calls": g["calls"], "mean_rows": m,
               "dtypes": sorted(g["dtypes"])}
        if time.perf_counter() - t0 < budget_s:
            per = bench_lora(m, k, n, vjp) if kind.startswith("lora") else bench_stq(m, k, n, vjp)
            rec.update(per_call_s=per, est_s=per * g["calls"])
        out.append(rec)
    return out


def table(rec, setup, env, micro):
    st, pr, t = rec["stats"], rec["prof"], rec["t_step_s"]
    g = lambda k: float(pr.get(k, 0.0))  # noqa: E731
    pct = lambda s: f"{100.0 * s / t:5.1f}%" if t > 0 else "  n/a"  # noqa: E731
    sread, sdec = g("spec_t_read"), g("spec_t_decode")
    core_read, core_dec = st["t_read"] - sread, st["t_decode"] - sdec
    moe = g("fwd_moe_routed") + g("bwd_moe_routed")
    rows = [
        ("expert bank read, core 21-39 (t_read)", core_read,
         f"{(st['bytes_read'] - st.get('spec_bytes_read', 0)) / 1e9:.1f} GB"),
        ("expert decode, core 21-39 (t_decode, incl. per-expert eval)", core_dec, ""),
        ("routed MoE GEMMs + gather/scatter (fwd+bwd, excl. read/decode)", moe - core_read - core_dec,
         f"fwd {g('fwd_moe_routed'):.1f} / bwd {g('bwd_moe_routed'):.1f} s incl. read+decode"),
        ("L20 frozen spec layer (attn + indexer + compressor + MoE)", g("spec_layers"),
         f"of which read {sread:.1f} s ({st.get('spec_bytes_read', 0) / 1e9:.1f} GB) + decode {sdec:.1f} s"),
        ("fwd A1: q/kv STQ + LoRA (wq_a, wq_b, wkv), norms, rope, fp8", g("fwd_A1"), ""),
        ("fwd indexer (index sources 24/28/32/36)", g("fwd_indexer"), ""),
        ("fwd sparse attention core", g("fwd_core"), ""),
        ("fwd A2 (wo_a/wo_b STQ + LoRA) + hc + F1 + gate", g("fwd_A2_F1_gate"), ""),
        ("fwd shared expert (STQ + LoRA) + F2", g("fwd_shared_F2"), ""),
        ("head fwd + bwd (per row)", g("head_fwd_bwd"), ""),
        ("bwd F2 vjp (ffn side kept)", g("bwd_ffn_side_kept") + g("bwd_recompute_ffn_side"), ""),
        ("bwd shared expert + gate + F1 vjp", g("bwd_shared_gate_F1"), ""),
        ("bwd recompute A1 + core, A2 vjp", g("bwd_recompute_attn_A2vjp"), ""),
        ("bwd sparse attention core (+ d shared_kv)", g("bwd_core"), ""),
        ("bwd A1 vjp (q/kv STQ + LoRA)", g("bwd_A1vjp"), ""),
        ("bwd comp_wkv (L20 compressor tail vjp)", g("bwd_comp_wkv"), ""),
        ("entry load", g("load_entry"), ""),
    ]
    known = sum(v for k, v in pr.items() if not k.startswith("spec_t_"))
    rows.append(("unaccounted (python between ticks, D19 fold; the hashing hook is excluded)", t - known, ""))
    ec = micro.get("eval_cost_s", 0.0)
    L = [f"B20_PROFILE {time.strftime('%F %T')} b20fast profile: ONE training step as the trainer computes it "
         f"(step_grads, rpp {rec['rpp']}, comp_wkv on, all flags off, GEMM probe on)",
         f"host {env.get('host')} device {env['device'].get('device_name')} ({env['device'].get('architecture')}, "
         f"MLX_METAL_GPU_ARCH={env.get('MLX_METAL_GPU_ARCH')}), macOS {env.get('macos')}, MLX {env.get('mlx')}",
         f"rows {setup['row_ids']} (groups {setup['group_ids']}) tokens {setup['tokens']} masked {setup['masked']}; "
         f"adapter {Path(setup['adapter']).parent.name}/{Path(setup['adapter']).name} sha {setup['adapter_sha256'][:12]}",
         f"TOTAL {t:.1f} s/step | peak MLX memory {rec['peak_gb']:.1f} GB | evals {st['evals']} "
         f"(~{st['evals'] * ec:.1f} s at {ec * 1e6:.0f} us per eval round trip) | route flips {st['route_flips_recompute']}",
         f"{'segment (wall s, each ends at an eval)':66s} {'s':>8s} {'%':>6s}"]
    for name, v, note in rows:
        L.append(f"{name:66s} {v:8.1f} {pct(v)}  {note}".rstrip())
    att = micro.get("attribution", [])
    byk = {}
    for a in att:
        if "est_s" in a:
            k = a["kind"].split("@")[0] + ("@spec" if "@spec" in a["kind"] else "")
            byk[k] = byk.get(k, 0.0) + a["est_s"]
    if byk:
        L.append("attributed GEMM time (isolated replay, calls x timed call at mean rows; stq incl. both Hadamards and "
                 "the per-call fp16->fp32 cast; NOT additive with the wall segments): "
                 + ", ".join(f"{k} {v:.1f} s" for k, v in sorted(byk.items(), key=lambda kv: -kv[1])))
    dts = sorted({(a["kind"].split("@")[0], d) for a in att for d in a["dtypes"]})
    L.append("GEMM input dtypes seen (probe, kind: x-dtype x w-dtype): "
             + ", ".join(f"{k}: {d}" for k, d in dts))
    for name, b in micro.get("gemm_dtypes", {}).items():
        L.append(f"GEMM {name}: fp32 as trainer (cast/call) {b['fp32_cast_per_call'] * 1e3:.3f} ms, fp32 resident "
                 f"{b['fp32_resident'] * 1e3:.3f} ms (x{b['speedup_fp32_resident_vs_trainer']:.2f}), fp16 "
                 f"{b['fp16'] * 1e3:.3f} ms (x{b['speedup_fp16_vs_trainer']:.2f}), bf16 {b['bf16'] * 1e3:.3f} ms "
                 f"(x{b['speedup_bf16_vs_trainer']:.2f}); rel err vs f64 fp32 {b['rel_err_vs_f64']['fp32']:.1e} "
                 f"fp16 {b['rel_err_vs_f64']['fp16']:.1e} bf16 {b['rel_err_vs_f64']['bf16']:.1e}")
    te = (setup.get("tier") or {}).get("fp32_matmul_rel_err")
    if isinstance(te, (int, float)):
        L.append(f"tier check (512x2048 @ 2048x1024 fp32 vs f64): rel err {te:.2e}")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    FC.common_args(ap)
    ap.add_argument("--micro-budget-s", type=float, default=240.0)
    a = ap.parse_args(argv)
    out = Path(a.out_dir) / "off_a"
    if (out / "result.json").exists():
        raise SystemExit(f"{out}/result.json exists (never overwritten)")
    out.mkdir(parents=True, exist_ok=True)
    FC.Guard(out, a.deadline_s, a.abort_file)
    FC._LOGP_DIR[0] = str(out)
    B, model, lora, scale, rows, fns, info = FC.setup(a)
    if a.prewarm:
        info["prewarm"] = FC.prewarm(a.pack, [20] + list(model.layers))
    rec, acc = FC.run_variant(B, model, lora, scale, rows, fns, "off_a", {}, probe=True)
    env = FC.env_info()
    FC.save(out, rec, acc, env, info)  # the OFF reference lands before any micro-benchmark
    print(f"step {rec['t_step_s']:.1f} s, peak {rec['peak_gb']:.1f} GB", flush=True)
    del acc
    micro = {"eval_cost_s": eval_cost()}
    shapes = {"expert w1/w3 [53x5120]@[5120x2304]": None, "expert w2 [53x2304]@[2304x5120]": None,
              "trunk wq_b [1024x1280]@[1280x32768]": (1024, 1280, 32768)}
    exp = [p for p in rec.get("probe", []) if p[0] == "expert"]
    if exp:
        m = max(1, int(round(sum(p[8] for p in exp) / sum(p[7] for p in exp))))
        shapes = {f"expert w1/w3 [{m}x5120]@[5120x2304]": (m, 5120, 2304),
                  f"expert w2 [{m}x2304]@[2304x5120]": (m, 2304, 5120),
                  "trunk wq_b [1024x1280]@[1280x32768]": (1024, 1280, 32768)}
    micro["gemm_dtypes"] = {k: FC_bench(v) for k, v in shapes.items() if v is not None}
    left = a.deadline_s - (time.perf_counter() - T_START) - 150.0  # stay inside the hard deadline
    micro["attribution"] = attribute(rec.get("probe", []), max(0.0, min(a.micro_budget_s, left)))
    (out / "profile.json").write_text(json.dumps({"record": {k: v for k, v in rec.items() if k != "rows"},
                                                  "setup": info, "env": env, "micro": micro}, indent=1, default=str))
    txt = table(rec, info, env, micro)
    (out / "profile.txt").write_text(txt)
    sys.stdout.write(txt)
    return 0


def FC_bench(v):
    return bench_gemm_dtypes(*v)


if __name__ == "__main__":
    sys.exit(main())
