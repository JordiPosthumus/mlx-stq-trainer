#!/usr/bin/env python3
"""ROUND 1 SFT arms (kforge PLAN_ROUND1_2026-11-02): code-span SFT on round-1 rows + the round-0b held-out read.

  MLX_METAL_GPU_ARCH=applegpu_g16s tools/with_gpu_lock.sh r1-<arm> -- python tools/r1sft_r0_train.py \
      --pack <pack-subset> --entries <round1 cache root>,<round0 cache root> --data round1-<arm>.rows.jsonl \
      --arm A --data-sha <sha256 of the rows file> --train-bindings <json> \
      --heldout-data <round0.rows.jsonl> --heldout-groups <round0b-offline-heldout-groups.txt> --ref-dir <r0-ref> \
      --base-identity tools/base_identity_stq175.json --out <run dir>

The file name contains 'r0_train.py' on purpose: tools/run_guard.sh resolves the trainer by that pattern.
Pre-registered (fail closed, PLAN_ROUND1 3): objective sft_code (cotangent 1/(|C| k_g) on the row's comment-free code
tokens, 0 elsewhere; k_g = rows in the group), sites attention + shexp, r64 / alpha 128, lr 1e-4, gps 4, rpp 2,
data-seed 1031, 112 steps, ckpts at 56 / 112, judged 112, init = the pinned round-0 init r0-main-init (B = 0).
Held-out read (step 0 and every ckpt): the 40 round-0b held-out groups under TRUE labels: per task D = mean_j (c_p -
c_nj) with c over code_span vs the r0-ref reference; task-equal mean; exact one-sided sign-flip p; plus the style
guard quantities on the held-out POSITIVES: mean (logp - ref) over the answer's non-code tokens (prose, EOS excluded)
and over its code span. Writes <out>/heldout-step-NNNNNN.json.
"""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

TREE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TREE / "src"))
sys.path.insert(0, str(TREE / "bench"))
sys.path.insert(0, str(TREE / "tools"))
import benchlib  # noqa: E402
import power  # noqa: E402
import r0_train as R0  # noqa: E402
import r0b_objective as OB  # noqa: E402
from exl3_mlx import block  # noqa: E402
from exl3_mlx import stqtrain as T  # noqa: E402
from exl3_mlx.precision import require_tier_a  # noqa: E402

PREREG = {"lr": 1e-4, "rank": 64, "alpha": 128.0, "groups_per_step": 4, "rows_per_pass": 2, "seed": 1031,
          "data_seed": 1031, "steps": 112, "ckpt_steps": (56, 112), "judged": 112,
          "sites": "wq_a,wq_b,wkv,wo_a,wo_b,w1,w2,w3"}
EOS = 1


def load_sft_groups(path, idx, row_cap):
    """round1 arm rows: every row a positive; meta: task, group, code_spans_nocomment (answer-relative [a, b) list),
    tokens (= len(input_ids) - loss_start). Groups = consecutive rows with the same group id."""
    path = Path(path)
    raw = path.read_bytes()
    rows = [json.loads(x) for x in raw.decode().splitlines() if x.strip()]
    meta = json.loads(Path(str(path) + ".meta.json").read_text())
    if len(meta) != len(rows):
        raise SystemExit(f"{path}: {len(rows)} rows / {len(meta)} meta")
    out, missing = [], []
    for i, (r, m) in enumerate(zip(rows, meta)):
        n = len(r["input_ids"]) - int(r["loss_start"])
        if m.get("role") != "pos" or r["input_ids"][-1] != EOS:
            raise SystemExit(f"{path} row {i}: not a positive ending in EOS")
        if int(m["tokens"]) != n:
            raise SystemExit(f"{path} row {i}: meta tokens {m['tokens']} != {n}")
        if len(r["input_ids"]) > row_cap:
            raise SystemExit(f"{path} row {i}: {len(r['input_ids'])} ids > row cap {row_cap}")
        sp = [tuple(x) for x in m["code_spans_nocomment"]]
        cs = tuple(m["code_span"])
        if not sp or any(not (cs[0] <= a < b <= cs[1]) for a, b in sp) or not (0 <= cs[0] < cs[1] <= n - 1):
            raise SystemExit(f"{path} row {i}: spans {sp} / code_span {cs} invalid for n={n}")
        key = T.tokens_hex(r["input_ids"][:-1])
        row = {"i": i, "input_ids": r["input_ids"], "loss_start": int(r["loss_start"]), "weight": 1.0, "role": "pos",
               "task": m["task"], "group": int(m["group"]), "code_span": cs, "nc_spans": sp, "entry": idx.get(key)}
        if row["entry"] is None:
            missing.append(i)
        out.append(row)
    if missing:
        raise SystemExit(f"{path}: {len(missing)} rows have no prefix entry (first {missing[:10]})")
    groups = []
    for row in out:
        if groups and groups[-1][0]["group"] == row["group"]:
            groups[-1].append(row)
        else:
            if any(g[0]["group"] == row["group"] for g in groups):
                raise SystemExit(f"{path}: group {row['group']} is not contiguous")
            groups.append([row])
    return groups, hashlib.sha256(raw).hexdigest()


def code_mask(n, spans):
    m = np.zeros(n, np.float32)
    for a, b in spans:
        m[a:b] = 1.0
    return m


def sft_code_scale(n, spans, k):
    """cotangent on NLL_t: 1/(|C| k) on the comment-free code tokens, 0 elsewhere (descent lowers code NLL)."""
    m = code_mask(n, spans)
    c = float(m.sum())
    if c <= 0:
        raise ValueError("empty code span")
    w = (m / np.float32(c * k)).astype(np.float32)
    return lambda nll: w


def heldout_read(model, ho_groups, lora, scale, ref):
    rows = [r for g in ho_groups for r in g]
    lps = {R0.row_id(r): model.logprob(r, lora, scale) for r in rows}
    cr = R0._code_rows(rows, lps, ref)
    by = {}
    for r in cr:
        by.setdefault(r["task"], []).append(r)
    task_d = []
    for t, rs in sorted(by.items()):
        p = [x for x in rs if x["role"] == "pos"][0]
        ns = [x for x in rs if x["role"] == "neg"]
        task_d.append(sum(p["c"] - x["c"] for x in ns) / len(ns))
    prose, code = [], []
    for r in rows:
        if r["role"] != "pos":
            continue
        d = np.asarray(lps[R0.row_id(r)], np.float64) - ref[R0.row_id(r)].astype(np.float64)
        n = len(d)
        a, b = r["code_span"]
        pm = np.ones(n, bool)
        pm[a:b] = False
        pm[n - 1] = False  # EOS
        prose.append(float(d[pm].mean()) if pm.any() else 0.0)
        code.append(float(d[a:b].mean()))
    ub, se = OB.upper_bound(task_d)
    return {"heldout": dict(OB.train_aggregate(cr), task_D=task_d, D=float(np.mean(task_d)),
                            p_signflip=OB.sign_flip_p(task_d), UB=ub, SE=se, n_tasks=len(task_d)),
            "style": {"dP_prose": float(np.mean(prose)), "dP_code": float(np.mean(code)), "n_pos": len(prose)},
            "rows": cr}


def train_subset(groups, n=32):
    """REVIEW_ROUND1 B1: a fixed, seeded 32-row subset of the arm's training rows for the TRAIN_DELIVERED read."""
    rows = [r for g in groups for r in g]
    rng = np.random.default_rng(20261102)
    return [rows[int(k)] for k in sorted(rng.choice(len(rows), size=min(n, len(rows)), replace=False))]


def train_nll(model, rows, lora, scale):
    """mean comment-free code-span NLL (nats/token) per row, row-mean."""
    v = []
    for r in rows:
        lp = np.asarray(model.logprob(r, lora, scale), np.float64)
        m = code_mask(len(lp), r["nc_spans"]).astype(bool)
        v.append(float(-lp[m].mean()))
    return {"mean": float(np.mean(v)), "rows": v}


def train_contrast(model, groups, lora, scale, ref):
    """PLAN_CT TRAIN_DELIVERED_CT: task-equal mean over the groups of mean_j (c_p - c_nj), c over code_span vs ref."""
    v = []
    for g in groups:
        c = [OB.code_c(model.logprob(r, lora, scale), ref[R0.row_id(r)], r["code_span"]) for r in g]
        v.append(float(np.mean([c[0] - x for x in c[1:]])))
    return float(np.mean(v))


def main():
    ap = argparse.ArgumentParser()
    for f in ("--pack", "--entries", "--data", "--arm", "--data-sha", "--train-bindings", "--heldout-data",
              "--heldout-groups", "--ref-dir", "--base-identity", "--init", "--out"):
        ap.add_argument(f, required=True)
    ap.add_argument("--heldout-summary", default=None)
    ap.add_argument("--objective", choices=("sft_code", "ipo_code"), default="sft_code",
                    help="ipo_code: PLAN_CT round-0b code-span contrast on round-0-format groups (pos + negs)")
    ap.add_argument("--lr", type=float, default=PREREG["lr"], help="only 1e-4 or 3e-4 (PLAN_ROUND1 v2 pilot rule)")
    ap.add_argument("--producer", default="dsv41-cpu")
    ap.add_argument("--row-cap", type=int, default=6145)
    ap.add_argument("--mlx-cache-limit-gb", type=float, default=8)
    ap.add_argument("--max-steps", type=int, default=None, help="SMOKE ONLY (refused unless --smoke)")
    ap.add_argument("--smoke", action="store_true", help="no pre-registration check on steps; marks the run SMOKE")
    ap.add_argument("--no-power-check", action="store_true")
    a = ap.parse_args()
    if a.arm not in ("A", "B", "C"):
        raise SystemExit("--arm must be A, B or C")
    if a.lr not in (1e-4, 3e-4):
        raise SystemExit("--lr must be 1e-4 or 3e-4 (pre-registered pilot choice)")
    if a.max_steps is not None and not a.smoke:
        raise SystemExit("--max-steps is a smoke-only flag")
    steps_total = a.max_steps if a.smoke and a.max_steps else PREREG["steps"]
    mx.set_cache_limit(int(a.mlx_cache_limit_gb) << 30)
    tier = require_tier_a()
    if not a.no_power_check:
        why = power.preflight()
        if why:
            raise SystemExit(f"power preflight refuses: {why}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    env = benchlib.environment(TREE)
    sites = tuple(s for s in block.SITES if s in PREREG["sites"].split(","))
    base_identity = json.loads(Path(a.base_identity).read_text())["base_identity"]
    t0 = time.perf_counter()
    model = T.Model(a.pack)
    roots = [Path(r) for r in a.entries.split(",")]
    idx = T.index_entries(*roots)
    if a.objective == "ipo_code":
        groups = R0.load_groups(a.data, idx, a.row_cap)
        dsha = hashlib.sha256(Path(a.data).read_bytes()).hexdigest()
        if any(not r.get("code_span") for g in groups for r in g):
            raise SystemExit("ipo_code: rows without code_span")
    else:
        groups, dsha = load_sft_groups(a.data, idx, a.row_cap)
    if dsha != a.data_sha:
        raise SystemExit(f"--data sha {dsha} != pre-registered --data-sha {a.data_sha}")
    r0groups = R0.load_groups(a.heldout_data, idx, a.row_cap, a.heldout_summary)
    ho_ids, ho_rec = R0.read_group_file(a.heldout_groups, r0groups)
    ho = [g for g in r0groups if g[0]["group"] in ho_ids]
    if len(ho) != 40:
        raise SystemExit(f"held-out groups: {len(ho)} != 40")
    ho_tasks = {g[0]["task"] for g in ho}
    leak = sorted({r["task"] for g in groups for r in g} & ho_tasks)
    if leak:
        raise SystemExit(f"training rows on held-out tasks: {leak}")
    rng = np.random.default_rng(PREREG["data_seed"])
    perm = rng.permutation(len(groups))
    groups = [groups[int(k)] for k in perm]
    perm_sha = hashlib.sha256(perm.astype("<i8").tobytes()).hexdigest()
    rows = [r for g in groups for r in g]
    allowed = json.loads(Path(a.train_bindings).read_text())
    trec = T.verify_training_entries(sorted({str(r["entry"]) for r in rows + [x for g in ho for x in g]}), allowed)
    init_sha = T.file_sha256(a.init)
    if init_sha != R0.ROUND0B_SHA["init"]:
        raise SystemExit(f"--init sha {init_sha} != the pinned round-0 init {R0.ROUND0B_SHA['init']}")
    lora = T.tensors_to_lora(T.load_tensors(a.init), model.layers, sites)
    if any(np.any(v) for k, v in T.lora_to_tensors(lora).items() if k.endswith("lora_b")):
        raise SystemExit("init B != 0")
    scale = PREREG["alpha"] / PREREG["rank"]
    opt = T.new_opt(T.lora_to_tensors(lora))
    chip = (env.get("device") or {}).get("device_name")
    hrows = [r for g in ho for r in g]
    ref = R0.reference_cache(model, hrows + (rows if a.objective == "ipo_code" else []), lora, out, a.ref_dir, chip)
    reused = ref.pop("__reused__")
    meta = {"env": env, "tier": tier, "args": vars(a), "prereg": PREREG, "steps_total": steps_total,
            "smoke": a.smoke, "data_sha256": dsha, "perm_sha256": perm_sha, "groups": len(groups), "rows": len(rows),
            "heldout": ho_rec, "init_sha256": init_sha, "entries_mix": trec["mix"], "ref_reused": reused,
            "t_load_s": time.perf_counter() - t0}
    (out / "run.json").write_text(json.dumps(meta, indent=1, default=str))
    R0.log(out, {"event": "start", "arm": a.arm, "groups": len(groups), "rows": len(rows), "data_sha256": dsha,
                 "perm_sha256": perm_sha, "init_sha256": init_sha, "ref_reused": reused, "smoke": a.smoke})
    # step-0 sanity: B == 0 -> c_r == 0 exactly on 3 held-out rows (the model IS the reference)
    rd0 = heldout_read(model, ho, lora, scale, ref)
    bad = [(r["i"], r["c"], r["c_full"]) for r in rd0["rows"] if r["c"] != 0.0 or r["c_full"] != 0.0]
    if bad or len(rd0["rows"]) != len(hrows):
        raise SystemExit(f"step-0 reference check (REVIEW_ROUND1 B3): {len(bad)} of {len(hrows)} held-out rows have "
                         f"c_r != 0 with B = 0 (first {bad[:5]})")
    if a.objective == "ipo_code":
        rng_s = np.random.default_rng(20261104)
        tr_sub = [groups[int(k)] for k in sorted(rng_s.choice(len(groups), size=min(32, len(groups)), replace=False))]
        tn0 = {"mean": train_contrast(model, tr_sub, lora, scale, ref)}
        ipo_a = argparse.Namespace(ipo_coef_pass="single", rows_per_pass=PREREG["rows_per_pass"], ipo_tau=OB.TAU,
                                   ipo_anchor_lambda=OB.ANCHOR_LAMBDA, _armc_swap=set(), _xsel=None)
    else:
        tr_sub = train_subset(groups)
        tn0 = train_nll(model, tr_sub, lora, scale)
    rd0["train_code_nll"] = tn0
    (out / "heldout-step-000000.json").write_text(json.dumps(rd0, indent=1))
    R0.log(out, {"event": "heldout_read", "step": 0, "D": rd0["heldout"]["D"], **rd0["style"]})
    step, cursor, epoch = 0, 0, 0
    gps, rpp = PREREG["groups_per_step"], PREREG["rows_per_pass"]
    while step < steps_total:
        if cursor >= len(groups):
            cursor, epoch = 0, epoch + 1
        chunk = groups[cursor:cursor + gps]
        cursor += len(chunk)
        t_step = time.perf_counter()
        if a.objective == "ipo_code":
            acc, toks, info, why = R0.ipo_step_grads(model, chunk, lora, scale, ref, ipo_a, {}, first_step=(step == 0))
            if why:
                R0.log(out, {"event": "stop", "step": step, "reason": why})
                raise SystemExit(why)
            loss, step_rows = info["loss"], [r for g in chunk for r in g]
        else:
            acc = None
        step_rows = step_rows if a.objective == "ipo_code" else []
        fns = []
        for g in (chunk if a.objective != "ipo_code" else []):
            for r in g:
                step_rows.append(r)
                fns.append(sft_code_scale(len(r["input_ids"]) - r["loss_start"], r["nc_spans"], len(g)))
        if a.objective != "ipo_code":
            loss, toks = 0.0, 0
        for b0 in range(0, len(step_rows) if a.objective != "ipo_code" else 0, rpp):
            sub, subf = step_rows[b0:b0 + rpp], fns[b0:b0 + rpp]
            res = [model.row_grads(sub[0], lora, scale, subf[0])] if len(sub) == 1 else \
                model.rows_grads(sub, lora, scale, subf)
            for r, fn, (grads, info) in zip(sub, subf, res):
                if info["route_flips_recompute"]:
                    raise SystemExit(f"router/replay mismatch on recompute (row {r['i']})")
                gt = T.lora_to_tensors(grads)
                acc = gt if acc is None else {k: (acc[k] + gt[k]).astype(np.float32) for k in acc}
                lp = np.asarray(info["logp"], np.float64)
                w = fn(None).astype(np.float64)
                loss += float(-(lp * w).sum())
                toks += len(lp)
        params = T.lora_to_tensors(lora)
        try:
            params, opt, st = T.clip_and_adam(params, acc, len(chunk), opt, lr=a.lr)
        except FloatingPointError as e:
            R0.log(out, {"event": "stop", "step": step, "reason": f"divergence: {e}"})
            raise SystemExit(f"divergence at step {step + 1}: {e}")
        lora = T.tensors_to_lora(params, model.layers, sites)
        step += 1
        R0.log(out, {"event": "step", "step": step, "epoch": epoch, "loss": loss / len(chunk),
                     "grad_norm": st["grad_norm"], "clip_scale": st["clip_scale"], "tokens": toks,
                     "rows": len(step_rows), "t_step_s": time.perf_counter() - t_step,
                     "peak_gb": mx.get_peak_memory() / 1e9})
        pwr = None if a.no_power_check else power.midrun()
        if pwr:
            d = R0.save_ckpt(out, step, lora, opt, {"step": step, "power_stop": pwr}, _Args(), base_identity)
            R0.log(out, {"event": "power_stop", "step": step, "reason": pwr, "ckpt": str(d)})
            raise SystemExit(f"power stop: {pwr}")
        if step in PREREG["ckpt_steps"] or step == steps_total:
            d = R0.save_ckpt(out, step, lora, opt, {"step": step, "epoch": epoch, "init_sha256": init_sha,
                                                    "arm": a.arm, "data_sha256": dsha}, _Args(), base_identity)
            rd = heldout_read(model, ho, lora, scale, ref)
            rd["step"] = step
            if a.objective == "ipo_code":
                rd["train_D"] = train_contrast(model, tr_sub, lora, scale, ref)
            else:
                rd["train_code_nll"] = train_nll(model, tr_sub, lora, scale)
                rd["train_code_nll_drop"] = tn0["mean"] - rd["train_code_nll"]["mean"]
            (out / f"heldout-step-{step:06d}.json").write_text(json.dumps(rd, indent=1))
            R0.log(out, {"event": "heldout_read", "step": step, "D": rd["heldout"]["D"],
                         "p": rd["heldout"]["p_signflip"], **rd["style"], "ckpt": str(d)})
    jd = out / "ckpt" / f"step-{step:06d}"
    (out / "JUDGED").write_text(str(jd) + "\n")
    R0.log(out, {"event": "end", "step": step, "judged": str(jd), "smoke": a.smoke,
                 "t_total_s": time.perf_counter() - t0})


class _Args:
    rank = PREREG["rank"]
    alpha = PREREG["alpha"]
    objective = "sft_code"


if __name__ == "__main__":
    main()
