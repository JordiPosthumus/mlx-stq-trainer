#!/usr/bin/env python3
"""GPU check of the B20 --trim-tail speedup (kforge PLAN_B20 section 13.1, pre-registered test): on real rows and a
non-zero adapter (the pilot's step-16 adapter), the masked loss and every LoRA gradient tensor (incl. comp_wkv at L20)
with vs without the trim, plus the route indices on the kept positions.

  MLX_METAL_GPU_ARCH=... tools/with_gpu_lock.sh b20-trim -- python tools/b20_trim_check.py \
      --pack <pack view> --entries <root[,root]> --data <b20 rows file> --data-sha <sha256> \
      --adapter <run>/ckpt/step-000016/adapter [--rows 4] [--train-bindings <json>] [--out-json <path>]

Rows: the rows/2 'repair' and rows/2 'onpolicy' positives (with entries on this host) with the largest trims
(b20_r0_train.trim_row: most supervised tokens after the last token in M). The adapter is loaded exactly as the
trainer's --init path (b20_r0_train.lora_from_file: tensors_to_lora + comp_layers), scale = alpha / rank from
adapter_config.json. Per row, one row per call: model.rows_grads([row], lora, scale, [sft_diff_scale(M)]) untrimmed vs
trimmed. PASS iff for every row |loss_t - loss_u| <= 1e-5 * |loss_u|, every gradient tensor's relative L2
||g_t - g_u|| / ||g_u|| <= 1e-3 (0 when both are 0), the route indices equal on the kept positions (info['route_idx']
per layer, first len(trimmed ids) - 1 positions) and no recompute route flips. Writes the JSON and prints PASS / FAIL;
exit 0 / 1.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

TREE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TREE / "tools"))
import b20_r0_train as B  # noqa: E402

T = B.T
LOSS_REL, GRAD_REL = 1e-5, 1e-3
STRATA = ("repair", "onpolicy")


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    for f in ("--pack", "--entries", "--data", "--data-sha", "--adapter"):
        ap.add_argument(f, required=True)
    ap.add_argument("--rows", type=int, default=4, help="even: rows/2 per stratum (repair, onpolicy)")
    ap.add_argument("--ddiff-probe", default=str(B.DDIFF_DEFAULT))
    ap.add_argument("--row-cap", type=int, default=8192)
    ap.add_argument("--train-bindings", default=None, help="verify the chosen rows' entries against this list")
    ap.add_argument("--out-json", default=None, help="default ./b20_trim_check-<time>.json (never overwritten)")
    ap.add_argument("--mlx-cache-limit-gb", type=float, default=8)
    return ap.parse_args(argv)


def pick_rows(groups, n):
    """rows/2 positives per stratum with the largest tail trim (ties: file order)."""
    if n < 2 or n % 2:
        raise SystemExit(f"--rows {n}: an even number >= 2")
    out = []
    for s in STRATA:
        cand = [(B.trim_row(g[0])[1]["tail_removed"], g[0]["i"], g[0]) for g in groups
                if g[0]["stratum"] == s and g[0]["entry"] is not None]
        cand.sort(key=lambda x: (-x[0], x[1]))
        if len(cand) < n // 2:
            raise SystemExit(f"stratum {s}: {len(cand)} positives with entries here, need {n // 2}")
        out += [c[2] for c in cand[:n // 2]]
    return out


def rel_l2(gu, gt):
    du, dt = np.asarray(gu, np.float64), np.asarray(gt, np.float64)
    nu, nd = float(np.linalg.norm(du)), float(np.linalg.norm(dt - du))
    if nu == 0.0:
        return 0.0 if nd == 0.0 else float("inf")
    return nd / nu


def one_row(model, lora, scale, r):
    t, tinfo = B.trim_row(r)
    res = {}
    for tag, row in (("untrimmed", r), ("trimmed", t)):
        fn = B.sft_diff_scale(row["mask"])
        t0 = time.perf_counter()
        (grads, info), = model.rows_grads([row], lora, scale, [fn])
        lp = np.asarray(info["logp"], np.float64)
        res[tag] = {"grads": T.lora_to_tensors(grads), "loss": float(-(lp * fn(None).astype(np.float64)).sum()),
                    "logp": lp, "routes": info.get("route_idx"), "flips": int(info["route_flips_recompute"]),
                    "s": time.perf_counter() - t0}
    u, v = res["untrimmed"], res["trimmed"]
    dloss = abs(v["loss"] - u["loss"])
    rels = {k: rel_l2(u["grads"][k], v["grads"][k]) for k in sorted(u["grads"])}
    keys_ok = set(u["grads"]) == set(v["grads"])
    n_keep = len(t["input_ids"]) - 1
    route = {"checked": u["routes"] is not None and v["routes"] is not None, "mismatch_layers": []}
    if route["checked"]:
        for L in sorted(u["routes"]):
            a, b = np.asarray(u["routes"][L]), np.asarray(v["routes"].get(L))
            if b.shape != a[:n_keep].shape or not np.array_equal(a[:n_keep], b):
                route["mismatch_layers"].append(int(L))
    kept = len(v["logp"])
    worst = max(rels.values()) if rels else 0.0
    ok = (keys_ok and dloss <= LOSS_REL * abs(u["loss"]) and worst <= GRAD_REL and route["checked"]
          and not route["mismatch_layers"] and u["flips"] == 0 and v["flips"] == 0)
    comp = {k: rels[k] for k in rels if f".{T.COMP}." in k or ".compressor." in k}
    return {"row": r["i"], "task": r.get("task"), "stratum": r["stratum"], "trim": tinfo, "loss_untrimmed": u["loss"],
            "loss_trimmed": v["loss"], "abs_dloss": dloss, "loss_tol": LOSS_REL * abs(u["loss"]),
            "max_grad_rel_l2": worst, "worst_tensor": max(rels, key=rels.get) if rels else None,
            "grad_rel_l2": rels, "comp_wkv_rel_l2": comp, "grad_keys_equal": keys_ok,
            "logp_kept_max_abs_diff": float(np.abs(u["logp"][:kept] - v["logp"]).max()), "routes": route,
            "route_flips": [u["flips"], v["flips"]], "s": [u["s"], v["s"]], "pass": bool(ok)}


def main(argv=None):
    a = parse_args(argv)
    out = Path(a.out_json) if a.out_json else Path(f"b20_trim_check-{time.strftime('%Y%m%d-%H%M%S')}.json")
    if out.exists():
        raise SystemExit(f"{out} exists (never overwritten)")
    dd = B.load_ddiff(a.ddiff_probe)
    B.mx.set_cache_limit(int(a.mlx_cache_limit_gb) << 30)
    tier = B.require_tier_a()
    idx = T.index_entries(*[Path(r) for r in a.entries.split(",")])
    groups, dsha, strata = B.load_b20_groups(a.data, idx, a.row_cap, dd, missing_ok=True)
    if dsha != a.data_sha:
        raise SystemExit(f"--data sha {dsha} != --data-sha {a.data_sha}")
    rows = pick_rows(groups, a.rows)
    model = B.build_model(a.pack)
    if a.train_bindings is not None:
        T.verify_training_entries(sorted({str(r["entry"]) for r in rows}), json.loads(Path(a.train_bindings).read_text()),
                                  boundary=model.boundary)
    adir = Path(a.adapter)
    cfg = json.loads((adir / "adapter_config.json").read_text())
    apath = adir / "adapter.safetensors"
    asha = T.file_sha256(apath)
    if asha != cfg["adapter_sha256"]:
        raise SystemExit(f"{apath}: sha256 {asha} != adapter_config {cfg['adapter_sha256']}")
    comp = bool(cfg.get("comp_wkv_layers"))
    lora = B.lora_from_file(apath, model, B.model_sites(), comp, label="--adapter")
    scale = float(cfg["alpha"]) / int(cfg["rank"])
    nonzero_b = any(np.any(v) for k, v in T.lora_to_tensors(lora).items() if k.endswith("lora_b"))
    recs = [one_row(model, lora, scale, r) for r in rows]
    ok = all(r["pass"] for r in recs) and nonzero_b
    res = {"verdict": "PASS" if ok else "FAIL", "adapter": str(adir), "adapter_sha256": asha, "scale": scale,
           "comp_wkv_layers": cfg.get("comp_wkv_layers", []), "adapter_nonzero_B": nonzero_b, "data_sha256": dsha,
           "strata": strata, "tol": {"loss_rel": LOSS_REL, "grad_rel_l2": GRAD_REL}, "tier": tier,
           "rows": recs, "argv": sys.argv if argv is None else argv,
           "tool_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    out.write_text(json.dumps(res, indent=1, default=str) + "\n")
    for r in recs:
        print(f"row {r['row']} {r['stratum']}: tail {r['trim']['tail_removed']} dloss {r['abs_dloss']:.3g} "
              f"(tol {r['loss_tol']:.3g}) max grad rel-L2 {r['max_grad_rel_l2']:.3g} routes "
              f"{'ok' if not r['routes']['mismatch_layers'] else r['routes']['mismatch_layers']} -> "
              f"{'PASS' if r['pass'] else 'FAIL'}")
    if not nonzero_b:
        print("adapter has B == 0 everywhere: the check needs a trained (non-zero) adapter")
    print(f"{res['verdict']} ({out})", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
