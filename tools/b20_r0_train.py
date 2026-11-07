#!/usr/bin/env python3
"""B20 arm trainer (kforge PLAN_B20_2026-11-04 v2, E1): LoRA on layers 21-39 of DeepSeek V4.1-Flash-1017 (STQ 1.75bpw),
trained from boundary-20 prefix-cache entries with the diff-masked code-span SFT objective `sft_diff`; layer 20 runs
frozen (the forward-only spec port: compressor -> shared kv, index keys, candidate blocks) in front of the core layers.

  MLX_METAL_GPU_ARCH=applegpu_g16s tools/with_gpu_lock.sh b20-<arm> -- python tools/b20_r0_train.py \
      --pack <pack view (40 layers)> --entries <boundary-20 cache root[,root]> --data <b20 groups .rows.jsonl> \
      --arm B20-39-Q --data-sha <sha256 of the rows file> --train-bindings <json> --heldout-data <round0.rows.jsonl> \
      --heldout-groups <round0b-offline-heldout-groups.txt> [--s-ho <S_ho.json>] [--ref-dir <ref>] \
      --base-identity tools/base_identity_stq175.json --ddiff-probe <kforge>/tools/round1/ddiff_probe.py --lr 1e-4 \
      --out <run dir> [--pilot | --smoke --max-steps N]

The file name contains 'r0_train.py' on purpose: tools/run_guard.sh resolves the trainer by that pattern.
Data: round-0 GROUP format (r0_train.load_groups): one positive + exactly ONE negative per group; the positive's meta
carries code_spans_nocomment (answer-relative [a, b) list inside code_span) and stratum, the negative neg_class.
Objective sft_diff: per positive the cotangent of NLL_t is 1/|M| on M and 0 elsewhere, with
  M = (tokens of the positive's comment-free code spans) & (ddiff_probe.diff_masks(pos code ids, neg code ids, ctx=10)
      on the positive side, mapped back to supervised offsets);
negatives are never forwarded in a training step (they only define the mask); a row with empty M is refused at load.
The step is the D19 step: grads summed over the step's positives, divided by the number of groups, clip 1.0, Adam.
Pre-registered (fail closed): sites all 8 (attention + shexp) on layers 21-39, r64 / alpha 128, gps 4, rpp 2, data
seed 1031, 224 steps, ckpts 56/112/168/224, judged 224, lr in {1e-4, 3e-4}; init = a fresh seeded draw (B = 0, seed
1031, stqtrain.init_lora on layers 21-39) written to <out>/init.safetensors (sha in run.json), or --init with the same
layout (a second arm from the same draw). --pilot = 16 steps, ckpt + full reads at 16 (run marked PILOT).
Reads (step 0 and every ckpt -> <out>/heldout-step-NNNNNN.json): on the 40 held-out groups classic D (code_c,
task-equal, one-sided sign-flip p), D on S_ho, the style guard dP_prose / dP_code, and D_diff (ddiff_probe.pair_masks
ctx 5 + aggregate); on a fixed seeded 32-group training subset the masked-NLL mean (drop vs step 0), classic train D
and train D_diff. Log-probs come from ddiff_probe.logprobs_batched over Model.load_row (layer 20 per row, then the
core layers layer-major) after its parity check on the first batch (max abs diff vs Model.logprob <= 1e-4; else the
pass falls back to single-row Model.logprob). Step-0 reference check: B = 0 -> every held-out c == 0 and c_full == 0.

REPAIR-TRAJECTORY variant (kforge PLAN_REPAIRTRAIN_2026-11-07; `--objective sft_full`, default sft_diff = everything
above, byte-for-byte the B20 behaviour): data = POSITIVE-ONLY groups (r0_train.load_groups(pos_only=True); meta stratum
'repair_t2', anything else refused, incl. the builder's 'test_only'); M = EVERY supervised token (the whole Turn-2
response incl. EOS), cotangent 1/|M| (sft_diff_scale on an all-true mask); no negatives, no diff mask. PREREG_RT
(fail closed): same sites / layers / rank / alpha / gps / rpp / seeds as PREREG, variant RT1-Q (no comp_wkv) or RT1-KV
(--comp-wkv), lr in {5e-5, 1e-4}, 2 epochs = 2 * ceil(G / 4) steps, ckpts at 0.5/1/1.5/2 epochs, reads at epochs 1 and
2 (+ step 0), 60 <= G <= 400 groups; the judged checkpoint is chosen IN CODE by rt_judged (drift guard on the held-out
rows' mean c_full, threshold -0.015 nats/token: E2 if within, else E1) and written to JUDGED with the reason. Reads add
the measurement-only repair held-out set (--repair-heldout, strata ho_solve / ho_fail; tasks disjoint from training):
per-row mean delta log-prob over the Turn-2 tokens, the solve mean (one-sided sign-flip p) and the solve-minus-fail
contrast (label-permutation p). The train-subset read is masked NLL + dP (no train D / D_diff: no negatives).
"""
import argparse
import hashlib
import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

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

PREREG = {"objective": "sft_diff", "layers": [21, 39], "boundary": 20, "frozen_spec_layers": [20],
          "sites": "wq_a,wq_b,wkv,wo_a,wo_b,w1,w2,w3", "rank": 64, "alpha": 128.0, "lr_choices": (1e-4, 3e-4),
          "groups_per_step": 4, "rows_per_pass": 2, "seed": 1031, "data_seed": 1031, "steps": 224,
          "ckpt_steps": (56, 112, 168, 224), "judged": 224, "pilot_steps": 16, "ctx_train": 10, "ctx_read": 5,
          "train_subset_groups": 32, "train_subset_seed": 20261104, "heldout_groups": 40, "parity_tol": 1e-4}
PREREG_RT = {"objective": "sft_full", "layers": [21, 39], "boundary": 20, "frozen_spec_layers": [20],
             "sites": PREREG["sites"], "rank": 64, "alpha": 128.0, "variants": ("RT1-Q", "RT1-KV"),
             "lr_choices": (5e-5, 1e-4), "groups_per_step": 4, "rows_per_pass": 2, "seed": 1031, "data_seed": 1031,
             "epochs": 2, "ckpt_epochs": (0.5, 1.0, 1.5, 2.0), "read_epochs": (1.0, 2.0), "judged": "rt_judged",
             "drift_max": -0.015, "min_groups": 60, "max_groups": 400, "strata": ("repair_t2",),
             "heldout_strata": ("ho_solve", "ho_fail"), "train_subset_groups": PREREG["train_subset_groups"],
             "train_subset_seed": PREREG["train_subset_seed"], "heldout_groups": PREREG["heldout_groups"],
             "perm_n": 20000, "perm_seed": 20261107}
EOS = 1
DDIFF_DEFAULT =Path.home() / "Documents/Codex/2026-10-12/can-we-create-a-new-experiments/kforge/tools/round1/ddiff_probe.py"


def load_ddiff(path):
    """tools/round1/ddiff_probe.py imported BY PATH (never copied): diff_masks, pair_masks, aggregate, classic_D,
    logprobs_batched, subset_rows."""
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"--ddiff-probe {path}: not a file (the probe must be present on this host)")
    spec = importlib.util.spec_from_file_location("ddiff_probe", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name in ("diff_masks", "pair_masks", "aggregate", "classic_D", "logprobs_batched", "subset_rows"):
        if not hasattr(mod, name):
            raise SystemExit(f"{path}: no {name}")
    return mod


# ------------------------------------------------------------------------------------------------ objective (CPU)
def code_mask(n, spans):
    m = np.zeros(n, bool)
    for a, b in spans:
        m[int(a):int(b)] = True
    return m


def diff_mask(dd, row_p, row_n, ctx):
    """The positive's diverging-code mask M over its supervised tokens: comment-free code spans & the diff mask of
    (pos code span ids vs neg code span ids) with `ctx` right-context tokens, mapped back to supervised offsets.
    Returns (mask bool [n], info)."""
    n = len(row_p["input_ids"]) - row_p["loss_start"]
    a, b = row_p["code_span"]
    c, d = row_n["code_span"]
    ids_p = row_p["input_ids"][row_p["loss_start"] + a:row_p["loss_start"] + b]
    ids_n = row_n["input_ids"][row_n["loss_start"] + c:row_n["loss_start"] + d]
    mp, mn, ops = dd.diff_masks(ids_p, ids_n, ctx)
    dm = np.zeros(n, bool)
    dm[a:b] = mp
    nc = code_mask(n, row_p["nc_spans"])
    m = nc & dm
    return m, {"m_size": int(m.sum()), "diff_tokens": int(mp.sum()), "code_tokens": int(b - a),
               "nc_tokens": int(nc.sum()), "ops": len(ops), "diff_frac": float(mp.mean()) if b > a else 0.0}


def sft_diff_scale(mask):
    """cotangent on NLL_t: 1/|M| on M, 0 elsewhere (descent lowers the diverging code tokens' NLL). The step's 1/groups
    is applied by clip_and_adam (D19); one supervised row per group, so no k_g factor."""
    mask = np.asarray(mask, bool)
    m = int(mask.sum())
    if m <= 0:
        raise ValueError("empty diff mask M")
    w = (mask.astype(np.float32) / np.float32(m)).astype(np.float32)
    return lambda nll: w


# ------------------------------------------------------------------------------------------------ data (CPU)
def load_b20_groups(path, idx, row_cap, dd, ctx=PREREG["ctx_train"]):
    """Round-0 group format through r0_train.load_groups (pos + negs, code_span on both, entries for every row), then
    the B20 requirements: exactly one negative per group, the positive ends in EOS, meta code_spans_nocomment on the
    positive (inside code_span, EOS excluded), stratum on the positive, neg_class on the negative; M computed here
    (ctx 10) and stored on the positive as row['mask']; empty M refused. Returns (groups, rows-file sha256)."""
    path = Path(path)
    raw = path.read_bytes()
    groups = R0.load_groups(path, idx, row_cap)
    meta = json.loads(Path(str(path) + ".meta.json").read_text())
    meta = meta["rows"] if isinstance(meta, dict) else meta
    empty, strata = [], {}
    for g in groups:
        p = g[0]
        if len(g) != 2:
            raise SystemExit(f"{path}: group {p['group']} has {len(g) - 1} negatives; B20 groups hold exactly one")
        n_row = g[1]
        m = meta[p["i"]]
        n = len(p["input_ids"]) - p["loss_start"]
        if p["input_ids"][-1] != EOS:
            raise SystemExit(f"{path} row {p['i']}: positive does not end in EOS")
        sp = [tuple(int(v) for v in x) for x in (m.get("code_spans_nocomment") or [])]
        cs = p["code_span"]
        if not sp or any(not (cs[0] <= a < b <= cs[1]) for a, b in sp) or not (0 <= cs[0] < cs[1] <= n - 1):
            raise SystemExit(f"{path} row {p['i']}: code_spans_nocomment {sp} / code_span {cs} invalid for n={n}")
        if m.get("stratum") is None:
            raise SystemExit(f"{path} row {p['i']}: positive without a stratum")
        if n_row.get("neg_class") is None:
            raise SystemExit(f"{path} row {n_row['i']}: negative without neg_class")
        p["nc_spans"], p["stratum"] = sp, str(m["stratum"])
        mask, info = diff_mask(dd, p, n_row, ctx)
        p["mask"], p["mask_info"] = mask, info
        if info["m_size"] == 0:
            empty.append((p["group"], p["task"]))
        strata[p["stratum"]] = strata.get(p["stratum"], 0) + 1
    if empty:
        raise SystemExit(f"{path}: {len(empty)} groups with an EMPTY diff mask M (refused): {empty[:8]}")
    return groups, hashlib.sha256(raw).hexdigest(), strata


def train_subset(groups, n=PREREG["train_subset_groups"], seed=PREREG["train_subset_seed"]):
    """A fixed, seeded 32-GROUP subset of the training groups (the dose readouts: masked NLL, train D, train D_diff)."""
    rng = np.random.default_rng(seed)
    return [groups[int(k)] for k in sorted(rng.choice(len(groups), size=min(n, len(groups)), replace=False))]


# ------------------------------------------------------------------------------------------------ repair trajectories (RT)
def sft_full_mask(row):
    """The whole supervised span (Turn-2 response + EOS): the sft_full objective's M."""
    return np.ones(len(row["input_ids"]) - row["loss_start"], bool)


def _load_pos_only(path, idx, row_cap, strata):
    """r0_train.load_groups(pos_only=True) + the RT row contract: positive ends in EOS, code_span inside the answer
    (EOS excluded; kept for the style reads only), meta stratum in `strata`. Returns (groups, sha256, strata counts)."""
    path = Path(path)
    raw = path.read_bytes()
    groups = R0.load_groups(path, idx, row_cap, pos_only=True)
    meta = json.loads(Path(str(path) + ".meta.json").read_text())
    meta = meta["rows"] if isinstance(meta, dict) else meta
    counts = {}
    for g in groups:
        p = g[0]
        m = meta[p["i"]]
        n = len(p["input_ids"]) - p["loss_start"]
        if p["input_ids"][-1] != EOS:
            raise SystemExit(f"{path} row {p['i']}: positive does not end in EOS")
        cs = p["code_span"]
        if cs is None or not (0 <= cs[0] < cs[1] <= n - 1):
            raise SystemExit(f"{path} row {p['i']}: code_span {cs} invalid for n={n}")
        if m.get("stratum") not in strata:
            raise SystemExit(f"{path} row {p['i']}: stratum {m.get('stratum')!r} not in {strata} (refused)")
        p["stratum"] = str(m["stratum"])
        p["mask"] = sft_full_mask(p)
        p["mask_info"] = {"m_size": n, "diff_tokens": n, "code_tokens": int(cs[1] - cs[0]), "nc_tokens": None,
                          "ops": 0, "diff_frac": 1.0}
        counts[p["stratum"]] = counts.get(p["stratum"], 0) + 1
    return groups, hashlib.sha256(raw).hexdigest(), counts


def load_rt_groups(path, idx, row_cap):
    """Training rows of the repair-trajectory run (stratum repair_t2 only)."""
    return _load_pos_only(path, idx, row_cap, PREREG_RT["strata"])


def load_rt_heldout(path, idx, row_cap):
    """The measurement-only repair read set (strata ho_solve / ho_fail, each >= 3 rows)."""
    groups, sha, counts = _load_pos_only(path, idx, row_cap, PREREG_RT["heldout_strata"])
    if any(counts.get(s, 0) < 3 for s in PREREG_RT["heldout_strata"]):
        raise SystemExit(f"{path}: repair held-out set needs >= 3 rows per stratum, has {counts}")
    return groups, sha, counts


def rt_schedule(n_groups, gps=PREREG_RT["groups_per_step"]):
    """-> (steps_total, ckpt_steps, read_steps, e1_step) for G groups: 2 epochs of ceil(G / gps) steps (the last step
    of an epoch may hold fewer groups, as the loop's cursor does), ckpts at 0.5/1/1.5/2 epochs, reads at 1 and 2."""
    if not PREREG_RT["min_groups"] <= n_groups <= PREREG_RT["max_groups"]:
        raise SystemExit(f"{n_groups} groups outside the pre-registered [{PREREG_RT['min_groups']}, "
                         f"{PREREG_RT['max_groups']}] (UNDERPOWERED-DATA or a different data set)")
    spe = math.ceil(n_groups / gps)
    ck = tuple(sorted({max(1, int(round(f * spe))) for f in PREREG_RT["ckpt_epochs"]}))
    reads = tuple(int(round(f * spe)) for f in PREREG_RT["read_epochs"])
    return PREREG_RT["epochs"] * spe, ck, reads, spe


def label_perm_p(a, b, n=PREREG_RT["perm_n"], seed=PREREG_RT["perm_seed"]):
    """One-sided label-permutation p of mean(a) - mean(b) >= observed ((count + 1) / (n + 1), seeded)."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if len(a) == 0 or len(b) == 0 or not (np.isfinite(a).all() and np.isfinite(b).all()):
        return float("nan")
    x = np.concatenate([a, b])
    obs = a.mean() - b.mean()
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(n):
        q = rng.permutation(x)
        cnt += int(q[:len(a)].mean() - q[len(a):].mean() >= obs - 1e-12)
    return (cnt + 1) / (n + 1)


def _deltas(r, lps, ref):
    return np.asarray(lps[R0.row_id(r)], np.float64) - ref[R0.row_id(r)].astype(np.float64)


def train_read_rt(tr_sub, lps, ref):
    """RT dose readouts on the fixed training subset: masked NLL (= mean Turn-2 NLL incl. EOS) and dP full / code /
    prose (prose = answer tokens outside the code span, EOS excluded)."""
    nll, full, code, prose = [], [], [], []
    for g in tr_sub:
        p = g[0]
        lp = np.asarray(lps[R0.row_id(p)], np.float64)
        nll.append(float(-lp[p["mask"]].mean()))
        d = _deltas(p, lps, ref)
        a, b = p["code_span"]
        pm = np.ones(len(d), bool)
        pm[a:b] = False
        pm[-1] = False
        full.append(float(d.mean()))
        code.append(float(d[a:b].mean()))
        prose.append(float(d[pm].mean()) if pm.any() else 0.0)
    return {"masked_nll": {"mean": float(np.mean(nll)), "rows": nll}, "dP_full": float(np.mean(full)),
            "dP_code": float(np.mean(code)), "dP_prose": float(np.mean(prose))}


def repair_ho_read(rows, lps, ref):
    """Measurement-only repair read: per row the mean delta log-prob over the whole Turn-2 response (and its code span);
    solve mean with a one-sided sign-flip p (H1: verified held-out repairs got MORE likely), fail mean, and the
    solve-minus-fail contrast with a one-sided label-permutation p."""
    per = []
    for r in rows:
        d = _deltas(r, lps, ref)
        a, b = r["code_span"]
        per.append({"i": r["i"], "task": r["task"], "stratum": r["stratum"], "dP_full": float(d.mean()),
                    "dP_code": float(d[a:b].mean()), "n": int(len(d))})
    sol = [x["dP_full"] for x in per if x["stratum"] == "ho_solve"]
    fail = [x["dP_full"] for x in per if x["stratum"] == "ho_fail"]
    return {"n_solve": len(sol), "n_fail": len(fail),
            "dP_solve": float(np.mean(sol)) if sol else float("nan"), "p_solve_up": OB.sign_flip_p(sol) if sol else None,
            "dP_fail": float(np.mean(fail)) if fail else float("nan"),
            "contrast": float(np.mean(sol) - np.mean(fail)) if sol and fail else float("nan"),
            "p_contrast": label_perm_p(sol, fail), "rows": per}


def drift_of(rd):
    """The pre-registered drift meter: mean c_full (whole-answer mean delta log-prob) over every held-out row."""
    return float(np.mean([r["c_full"] for r in rd["rows"]]))


def rt_judged(drift_by_step, e1, e2, drift_max=PREREG_RT["drift_max"]):
    """Judged checkpoint (fail closed, every branch tested): E2 if its drift >= drift_max, else E1 if E1's is, else E1
    labelled DRIFTED; a missing / non-finite drift at E1 or E2 -> E1, UNDECIDABLE. Returns (step, label, reason)."""
    d1, d2 = drift_by_step.get(e1), drift_by_step.get(e2)
    fin = lambda x: isinstance(x, (int, float)) and math.isfinite(x)  # noqa: E731
    if not fin(d1) or not fin(d2):
        return e1, "UNDECIDABLE", f"drift E1 {d1} / E2 {d2} missing or non-finite; E1 judged"
    if d2 >= drift_max:
        return e2, "E2", f"E2 drift {d2:+.4f} >= {drift_max}"
    if d1 >= drift_max:
        return e1, "E1", f"E2 drift {d2:+.4f} < {drift_max}; E1 drift {d1:+.4f} within"
    return e1, "DRIFTED", f"E1 {d1:+.4f} and E2 {d2:+.4f} both < {drift_max}; E1 judged, labelled DRIFTED"


# ------------------------------------------------------------------------------------------------ reads
class Reader:
    """Per-token log-probs for an ORDERED row list: ddiff_probe.logprobs_batched over Model.load_row (layer 20 per row,
    core layers layer-major) in fixed batches, after the parity check of the pass's first batch against Model.logprob
    (max abs diff <= tol, else the whole pass falls back to single-row Model.logprob). Batching is fixed by (order,
    batch) so a reference pass and a read of the same list see the same batches."""

    def __init__(self, dd, model, batch, log, tol=PREREG["parity_tol"]):
        self.dd, self.model, self.batch, self.log, self.tol = dd, model, max(1, int(batch)), log, tol
        self.shim = SimpleNamespace(load_entry=model.load_row, Layer=T.Layer, row_head_tokens=T.row_head_tokens)
        self.mode = "batched" if self.batch > 1 else "single"
        self.checks = []

    def __call__(self, rows, lora, scale, tag):
        out, mode, t0 = {}, self.mode, time.perf_counter()
        comp = self.model._comp_for(lora, scale)  # a comp_wkv pair must reach layer 20 on the batched path too
        self.shim.load_entry = lambda e, n: self.model.load_row(e, n, comp)
        for b0 in range(0, len(rows), self.batch):
            chunk = rows[b0:b0 + self.batch]
            if mode == "batched":
                lps = self.dd.logprobs_batched(self.shim, self.model, chunk, lora, scale)
                if b0 == 0:
                    worst = 0.0
                    for r, lp in zip(chunk, lps):
                        single = np.asarray(self.model.logprob(r, lora, scale), np.float64)
                        worst = max(worst, float(np.abs(single - np.asarray(lp, np.float64)).max()))
                    rec = {"event": "batch_check", "pass": tag, "rows": [r["i"] for r in chunk],
                           "max_abs_diff_vs_single": worst, "ok": worst <= self.tol}
                    self.checks.append(rec)
                    self.log(rec)
                    if worst > self.tol:  # the whole pass falls back to the trainer's single-row path
                        mode = "single"
                        lps = [self.model.logprob(r, lora, scale) for r in chunk]
            else:
                lps = [self.model.logprob(r, lora, scale) for r in chunk]
            for r, lp in zip(chunk, lps):
                out[R0.row_id(r)] = np.asarray(lp, np.float32)
        self.log({"event": "read_pass", "pass": tag, "rows": len(rows), "mode": mode,
                  "s": round(time.perf_counter() - t0, 1), "peak_gb": mx.get_peak_memory() / 1e9})
        return out, mode


def reference_cache(reader, lists, lora, out, ref_dir, chip, entry_sha):
    """Scale-0 per-token references for each ordered row list, computed ONCE with the reader (zero LoRA structure:
    B = 0 and scale 0 -> exactly the base) and cached as <out>/ref/<row_id>.npy + .json (chip, entry sha, reader mode,
    batch, list sha). A --ref-dir is reused for a list only when EVERY row of it has a sidecar from the same chip, entry
    sha, reader mode, batch and list sha (all or nothing: the batches must be the ones the reads will see).
    Returns (ref {row_id: fp32}, {list tag: reused?})."""
    d = out / "ref"
    d.mkdir(exist_ok=True)
    ref, reused = {}, {}
    for tag, rows in lists.items():
        lsha = hashlib.sha256("\n".join(R0.row_id(r) for r in rows).encode()).hexdigest()
        want = {"chip": chip, "reader": reader.mode, "batch": reader.batch, "list_sha256": lsha}
        got = {}
        if ref_dir is not None:
            for r in rows:
                rid = R0.row_id(r)
                try:
                    sc = json.loads((Path(ref_dir) / f"{rid}.json").read_text())
                    arr = np.load(Path(ref_dir) / f"{rid}.npy")
                    n = len(r["input_ids"]) - r["loss_start"]
                    ok = (chip is not None and all(sc.get(k) == v for k, v in want.items())
                          and sc.get("entry_sha256") == entry_sha[str(r["entry"])] and arr.dtype == np.float32
                          and arr.shape == (n,) and bool(np.isfinite(arr).all()))
                except Exception:  # noqa: BLE001
                    ok = False
                if not ok:
                    got = {}
                    break
                got[rid] = (arr, sc)
        if got:
            for rid, (arr, sc) in got.items():
                np.save(d / f"{rid}.npy", arr)
                (d / f"{rid}.json").write_text(json.dumps(sc))
                ref[rid] = arr
            reused[tag] = True
            continue
        lps, mode = reader(rows, lora, 0.0, f"ref:{tag}")
        if mode != reader.mode:
            raise SystemExit(f"reference pass {tag}: reader fell back to {mode} (parity check failed); references "
                             f"must come from the reads' path - rerun with --read-batch 1")
        for r in rows:
            rid = R0.row_id(r)
            arr = lps[rid].astype(np.float32)
            np.save(d / f"{rid}.npy", arr)
            (d / f"{rid}.json").write_text(json.dumps(dict(want, entry_sha256=entry_sha[str(r["entry"])],
                                                           row=r["i"], entry=str(r["entry"]))))
            ref[rid] = arr
        reused[tag] = False
    return ref, reused


def heldout_read(ho, lps, ref, masks, dd, s_ho=None):
    """Classic D (code_c, task-equal, one-sided sign-flip p, UB/SE), D on S_ho, the style guard on the positives
    (dP_prose over non-code answer tokens EOS excluded, dP_code over the code span), D_diff (ctx-5 masks), the
    task-level correlation of D_diff and D (PLAN_B20 S1), and the per-row records."""
    rows = [r for g in ho for r in g]
    cr = R0._code_rows(rows, lps, ref)
    by = {}
    for r in cr:
        by.setdefault(r["task"], []).append(r)
    task_d = {}
    for t, rs in sorted(by.items()):
        p = [x for x in rs if x["role"] == "pos"][0]
        ns = [x for x in rs if x["role"] == "neg"]
        task_d[t] = sum(p["c"] - x["c"] for x in ns) / len(ns)
    td = [task_d[t] for t in sorted(task_d)]
    prose, code = [], []
    for r in rows:
        if r["role"] != "pos":
            continue
        dlt = np.asarray(lps[R0.row_id(r)], np.float64) - ref[R0.row_id(r)].astype(np.float64)
        n = len(dlt)
        a, b = r["code_span"]
        pm = np.ones(n, bool)
        pm[a:b] = False
        pm[n - 1] = False  # EOS
        prose.append(float(dlt[pm].mean()) if pm.any() else 0.0)
        code.append(float(dlt[a:b].mean()))
    ub, se = OB.upper_bound(td)
    delta = {r["i"]: np.asarray(lps[R0.row_id(r)], np.float64) - ref[R0.row_id(r)].astype(np.float64) for r in rows}
    c_code = {x["i"]: x["c"] for x in cr}
    agg = dd.aggregate(ho, masks, delta, OB.sign_flip_p, code_c=c_code)
    out = {"heldout": dict(OB.train_aggregate(cr), task_D=task_d, D=float(np.mean(td)), p_signflip=OB.sign_flip_p(td),
                           UB=ub, SE=se, n_tasks=len(td)),
           "style": {"dP_prose": float(np.mean(prose)), "dP_code": float(np.mean(code)), "n_pos": len(prose)},
           "ddiff": {k: v for k, v in agg.items() if k != "pairs_detail"}, "ddiff_pairs": agg["pairs_detail"],
           "rows": cr}
    common = [t for t in sorted(task_d) if t in agg["task_D_diff"]]
    if len(common) >= 3:
        x = np.asarray([task_d[t] for t in common]); y = np.asarray([agg["task_D_diff"][t] for t in common])
        cc = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else float("nan")
        out["task_corr_Ddiff_D"] = {"pearson": cc, "n": len(common)}
    if s_ho is not None:
        sd = [task_d[t] for t in sorted(task_d) if t in s_ho]
        out["S_ho"] = {"D": float(np.mean(sd)) if sd else float("nan"), "p_signflip": OB.sign_flip_p(sd) if sd else None,
                       "n_tasks": len(sd)}
    return out


def train_read(tr_sub, lps, ref, masks, dd):
    """Dose readouts on the fixed training subset from one log-prob pass over its rows: masked-NLL mean over the
    positives (mean over rows of the mean NLL on M), classic train D (task-equal mean of c_p - c_n), train D_diff."""
    nll = []
    for g in tr_sub:
        p = g[0]
        lp = np.asarray(lps[R0.row_id(p)], np.float64)
        nll.append(float(-lp[p["mask"]].mean()))
    rows = [r for g in tr_sub for r in g]
    c = {r["i"]: OB.code_c(lps[R0.row_id(r)], ref[R0.row_id(r)], r["code_span"]) for r in rows}
    delta = {r["i"]: np.asarray(lps[R0.row_id(r)], np.float64) - ref[R0.row_id(r)].astype(np.float64) for r in rows}
    agg = dd.aggregate(tr_sub, masks, delta, OB.sign_flip_p, code_c=c)
    cls = dd.classic_D(tr_sub, c, OB.sign_flip_p)
    return {"masked_nll": {"mean": float(np.mean(nll)), "rows": nll}, "train_D": cls["D"], "train_D_detail": cls,
            "train_D_diff": agg["D_diff"], "train_D_diff_detail": {k: v for k, v in agg.items() if k != "pairs_detail"}}


def dose_zone(train_d_diff):
    """PLAN_CT 7 B2 zones on train D_diff: < 0.005 UNDOSED, 0.005-0.025 U-DOSE, >= 0.025 DOSED."""
    if not isinstance(train_d_diff, float) or not math.isfinite(train_d_diff):
        return "unmeasurable"
    return "UNDOSED" if train_d_diff < 0.005 else ("U-DOSE" if train_d_diff < 0.025 else "DOSED")


# ------------------------------------------------------------------------------------------------ args / main
def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    for f in ("--pack", "--entries", "--data", "--arm", "--data-sha", "--train-bindings", "--heldout-data",
              "--heldout-groups", "--base-identity", "--out"):
        ap.add_argument(f, required=True)
    ap.add_argument("--heldout-summary", default=None)
    ap.add_argument("--s-ho", default=None, help="S_ho.json ({'S_ho': [tasks]}): D on the sensitivity subset")
    ap.add_argument("--ref-dir", default=None, help="scale-0 references (this trainer's sidecar format; all-or-nothing)")
    ap.add_argument("--init", default=None, help="init.safetensors of an earlier B20 run (same draw); default: fresh draw")
    ap.add_argument("--ddiff-probe", default=str(DDIFF_DEFAULT), help="kforge tools/round1/ddiff_probe.py (import by path)")
    ap.add_argument("--lr", type=float, required=True, help="1e-4 or 3e-4 (pre-registered pilot choice)")
    ap.add_argument("--producer", default="dsv41-cpu")
    ap.add_argument("--row-cap", type=int, default=8192)
    ap.add_argument("--read-batch", type=int, default=PREREG["rows_per_pass"], help="rows per forward in the reads")
    ap.add_argument("--mlx-cache-limit-gb", type=float, default=8)
    ap.add_argument("--comp-wkv", action="store_true",
                    help="also train a comp_wkv LoRA at the L20 compressor (the long-range KV layers 21-39 read)")
    ap.add_argument("--pilot", action="store_true", help="16 steps, ckpt + full reads at 16 (run marked PILOT)")
    ap.add_argument("--max-steps", type=int, default=None, help="SMOKE ONLY (refused unless --smoke)")
    ap.add_argument("--smoke", action="store_true", help="no pre-registration check on steps; marks the run SMOKE")
    ap.add_argument("--smoke-groups", type=int, default=None, help="SMOKE ONLY: train on the first N groups")
    ap.add_argument("--smoke-heldout", type=int, default=None, help="SMOKE ONLY: read the first N held-out groups")
    ap.add_argument("--no-power-check", action="store_true")
    ap.add_argument("--objective", choices=("sft_diff", "sft_full"), default="sft_diff",
                    help="sft_full = repair-trajectory SFT (PREREG_RT); default = B20 exactly")
    ap.add_argument("--variant", default=None, help="sft_full only: RT1-Q (no comp_wkv) or RT1-KV (--comp-wkv)")
    ap.add_argument("--repair-heldout", default=None, help="sft_full only: rt-ho.rows.jsonl (measurement-only read)")
    ap.add_argument("--repair-heldout-sha", default=None, help="sha256 of --repair-heldout (pre-registered)")
    return ap.parse_args(argv)


def check_prereg_rt(a):
    """Fail-closed checks of the repair-trajectory variant; steps depend on the frozen data (rt_schedule), so this
    returns (None, None, None, mode)."""
    if a.variant not in PREREG_RT["variants"]:
        raise SystemExit(f"--objective sft_full needs --variant in {PREREG_RT['variants']}")
    if (a.variant == "RT1-KV") != bool(a.comp_wkv):
        raise SystemExit(f"--variant {a.variant} and --comp-wkv {a.comp_wkv} disagree (RT1-KV <=> --comp-wkv)")
    if a.lr not in PREREG_RT["lr_choices"]:
        raise SystemExit(f"--lr must be one of {PREREG_RT['lr_choices']} (pre-registered)")
    if a.pilot:
        raise SystemExit("--pilot is a B20 mode; the RT variant has no pilot (use --smoke --max-steps for the gate)")
    if (a.max_steps is not None or a.smoke_groups is not None or a.smoke_heldout is not None) and not a.smoke:
        raise SystemExit("--max-steps / --smoke-groups / --smoke-heldout are smoke-only flags")
    if not a.smoke and not a.repair_heldout:
        raise SystemExit("--repair-heldout is pre-registered for the full RT run")
    if a.repair_heldout and not a.repair_heldout_sha:
        raise SystemExit("--repair-heldout needs --repair-heldout-sha")
    return None, None, None, ("SMOKE" if a.smoke else "FULL")


def check_prereg(a):
    """Fail-closed argument checks; returns (steps_total, ckpt_steps, judged, mode)."""
    if getattr(a, "objective", "sft_diff") == "sft_full":
        return check_prereg_rt(a)
    if getattr(a, "variant", None) or getattr(a, "repair_heldout", None):
        raise SystemExit("--variant / --repair-heldout belong to --objective sft_full")
    if a.lr not in PREREG["lr_choices"]:
        raise SystemExit(f"--lr must be one of {PREREG['lr_choices']} (pre-registered pilot choice)")
    if (a.max_steps is not None or a.smoke_groups is not None or a.smoke_heldout is not None) and not a.smoke:
        raise SystemExit("--max-steps / --smoke-groups / --smoke-heldout are smoke-only flags")
    if a.smoke and a.pilot:
        raise SystemExit("--smoke and --pilot are exclusive")
    if a.pilot:
        return PREREG["pilot_steps"], (PREREG["pilot_steps"],), PREREG["pilot_steps"], "PILOT"
    if a.smoke:
        n = a.max_steps or PREREG["steps"]
        return n, tuple(s for s in PREREG["ckpt_steps"] if s <= n), n, "SMOKE"
    return PREREG["steps"], PREREG["ckpt_steps"], PREREG["judged"], "FULL"


def model_spec():
    lo, hi = PREREG["layers"]
    return {"layers": range(lo, hi + 1), "boundary": PREREG["boundary"],
            "frozen_spec_layers": tuple(PREREG["frozen_spec_layers"])}


def draw_or_load_init(a, model, sites, out):
    """A fresh seeded init (B = 0) written to <out>/init.safetensors, or --init re-read (same layers x sites, B = 0)."""
    if a.init is None:
        lora = T.init_lora(model.weights, model.layers, sites, PREREG["rank"], PREREG["seed"])
        if a.comp_wkv:  # PLAN_B20 section 12: comp_wkv at L20 (own PCG64 stream: the 8-site draws are unchanged)
            lora = T.init_comp_lora(lora, model.spec_weights[model.spec_kv_source], model.spec_kv_source,
                                    PREREG["rank"], PREREG["seed"])
        path = out / "init.safetensors"
        sha = T.save_tensors(T.lora_to_tensors(lora), path)
        src = {"source": "fresh", "seed": PREREG["seed"], "rank": PREREG["rank"], "drawn_by": "stqtrain.init_lora",
               "comp_wkv": ([model.spec_kv_source] if a.comp_wkv else []),
               "comp_drawn_by": ("stqtrain.init_comp_lora (own PCG64(seed) stream)" if a.comp_wkv else None)}
    else:
        tensors = T.load_tensors(a.init)
        lora = T.tensors_to_lora(tensors, model.layers, sites)
        if set(tensors) != set(T.lora_to_tensors(lora)):
            raise SystemExit(f"--init {a.init}: tensors do not match layers {model.layers} x sites {sites}")
        if bool(T.comp_layers(tensors)) != bool(a.comp_wkv):
            raise SystemExit(f"--init {a.init}: comp_wkv layers {T.comp_layers(tensors)} vs --comp-wkv {a.comp_wkv}")
        path, sha = Path(a.init), T.file_sha256(a.init)
        src = {"source": "file", "path": str(path)}
    tl = T.lora_to_tensors(lora)
    if any(np.any(v) for k, v in tl.items() if k.endswith("lora_b")):
        raise SystemExit("init B != 0")
    for k, v in tl.items():
        r = v.shape[1] if k.endswith("lora_a") else v.shape[0]
        if r != PREREG["rank"]:
            raise SystemExit(f"init {k}: rank {r} != {PREREG['rank']}")
    return lora, sha, dict(src, path=str(path))


def main(argv=None):
    a = parse_args(argv)
    steps_total, ckpt_steps, judged, mode = check_prereg(a)
    dd = load_ddiff(a.ddiff_probe)
    mx.set_cache_limit(int(a.mlx_cache_limit_gb) << 30)
    tier = require_tier_a()
    if not a.no_power_check:
        why = power.preflight()
        if why:
            raise SystemExit(f"power preflight refuses: {why}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    log = lambda rec: R0.log(out, rec)  # noqa: E731
    env = benchlib.environment(TREE)
    sites = tuple(s for s in block.SITES if s in PREREG["sites"].split(","))
    if len(sites) != 8:
        raise SystemExit(f"sites {sites} != the 8 pre-registered sites")
    base_identity = json.loads(Path(a.base_identity).read_text())["base_identity"]
    t0 = time.perf_counter()
    model = T.Model(a.pack, **model_spec())
    roots = [Path(r) for r in a.entries.split(",")]
    idx = T.index_entries(*roots)
    rt = a.objective == "sft_full"
    if rt:
        groups, dsha, strata = load_rt_groups(a.data, idx, a.row_cap)
    else:
        groups, dsha, strata = load_b20_groups(a.data, idx, a.row_cap, dd)
    if dsha != a.data_sha:
        raise SystemExit(f"--data sha {dsha} != pre-registered --data-sha {a.data_sha}")
    # held-out: the listed groups of the round-0 file (this host holds entries for those rows only)
    ho_sha = hashlib.sha256(Path(a.heldout_data).read_bytes()).hexdigest()
    if a.heldout_summary is not None and R0._summary_sha(a.heldout_summary, a.heldout_data) != ho_sha:
        raise SystemExit(f"{a.heldout_data}: sha {ho_sha} != summary")
    work = out / "work"
    work.mkdir()
    sub = dd.subset_rows(a.heldout_data, a.heldout_groups, work)
    r0groups = R0.load_groups(sub, idx, a.row_cap, None)
    ho_ids, ho_rec = R0.read_group_file(a.heldout_groups, r0groups)
    ho = [g for g in r0groups if g[0]["group"] in ho_ids]
    if len(ho) != PREREG["heldout_groups"] and not (a.smoke and a.smoke_heldout):
        raise SystemExit(f"held-out groups: {len(ho)} != {PREREG['heldout_groups']}")
    if a.smoke and a.smoke_heldout:
        ho = ho[:a.smoke_heldout]
    if any(not r.get("code_span") for g in ho for r in g):
        raise SystemExit("held-out rows without code_span")
    ho_tasks = {g[0]["task"] for g in ho}
    leak = sorted({r["task"] for g in groups for r in g} & ho_tasks)
    if leak:
        raise SystemExit(f"training rows on held-out tasks: {leak}")
    rho, rho_rows, rho_rec = [], [], None
    if rt and a.repair_heldout:
        rho, rho_sha, rho_counts = load_rt_heldout(a.repair_heldout, idx, a.row_cap)
        if rho_sha != a.repair_heldout_sha:
            raise SystemExit(f"--repair-heldout sha {rho_sha} != pre-registered {a.repair_heldout_sha}")
        rleak = sorted({r["task"] for g in groups for r in g} & {g[0]["task"] for g in rho})
        if rleak:
            raise SystemExit(f"training rows on repair held-out tasks: {rleak}")
        rho_rows = [g[0] for g in rho]
        rho_rec = {"path": a.repair_heldout, "sha256": rho_sha, "strata": rho_counts, "rows": len(rho_rows)}
    s_ho = None
    if a.s_ho is not None:
        s_ho = set(json.loads(Path(a.s_ho).read_text())["S_ho"])
        if not s_ho <= {g[0]["task"] for g in r0groups if g[0]["group"] in ho_ids}:
            raise SystemExit("S_ho tasks are not all held-out tasks")
    rng = np.random.default_rng(PREREG["data_seed"])
    perm = rng.permutation(len(groups))
    groups = [groups[int(k)] for k in perm]
    perm_sha = hashlib.sha256(perm.astype("<i8").tobytes()).hexdigest()
    read_steps = None
    if rt:  # the schedule follows the frozen data size (PREREG_RT); smoke = --max-steps, read at the end only
        if a.smoke:
            steps_total = a.max_steps or 1
            ckpt_steps, read_steps, e1, e2 = (), (), steps_total, steps_total
        else:
            steps_total, ckpt_steps, read_steps, e1 = rt_schedule(len(groups))
            e2 = steps_total
        judged = "rt_judged"
    if a.smoke and a.smoke_groups:
        groups = groups[:a.smoke_groups]
    rows = [r for g in groups for r in g]
    hrows = [r for g in ho for r in g]
    allowed = json.loads(Path(a.train_bindings).read_text())
    trec = T.verify_training_entries(sorted({str(r["entry"]) for r in rows + hrows + rho_rows}), allowed,
                                     boundary=model.boundary)
    entry_sha = {d: json.loads((Path(d) / "entry.json").read_text()).get("sha256") for d in trec["per_entry"]}
    lora, init_sha, init_src = draw_or_load_init(a, model, sites, out)
    scale = PREREG["alpha"] / PREREG["rank"]
    opt = T.new_opt(T.lora_to_tensors(lora))
    chip = (env.get("device") or {}).get("device_name")
    tr_sub = train_subset(groups)
    trows = [r for g in tr_sub for r in g]
    ho_masks = dd.pair_masks(ho, PREREG["ctx_read"])
    tr_masks = None if rt else dd.pair_masks(tr_sub, PREREG["ctx_read"])
    reader = Reader(dd, model, a.read_batch, log)
    lists = {"heldout": hrows, "train_subset": trows}
    if rho_rows:
        lists["repair_ho"] = rho_rows
    ref, reused = reference_cache(reader, lists, lora, out, a.ref_dir, chip, entry_sha)
    masked_per_epoch = int(sum(g[0]["mask_info"]["m_size"] for g in groups))
    meta = {"env": env, "tier": tier, "args": vars(a), "prereg": {k: (list(v) if isinstance(v, tuple) else v)
                                                                  for k, v in (PREREG_RT if rt else PREREG).items()},
            "mode": mode, "steps_total": steps_total, "ckpt_steps": list(ckpt_steps), "judged": judged,
            "data_sha256": dsha, "perm_sha256": perm_sha, "groups": len(groups), "rows": len(rows),
            "positives_forwarded_per_epoch": len(groups), "masked_tokens_per_epoch": masked_per_epoch,
            "underpowered_data": masked_per_epoch < 1000, "strata": strata,
            "mask_frac": {"mean": float(np.mean([g[0]["mask_info"]["diff_frac"] for g in groups])),
                          "min_m": int(min(g[0]["mask_info"]["m_size"] for g in groups)),
                          "max_m": int(max(g[0]["mask_info"]["m_size"] for g in groups))},
            "heldout": dict(ho_rec, groups_used=len(ho), rows=len(hrows), data_sha256=ho_sha),
            "s_ho": None if s_ho is None else {"path": a.s_ho, "n": len(s_ho)},
            "train_subset": {"groups": len(tr_sub), "seed": PREREG["train_subset_seed"], "group_ids": [g[0]["group"] for g in tr_sub]},
            "init_sha256": init_sha, "init": init_src, "sites": list(sites), "entries_mix": trec["mix"],
            "ref_reused": reused, "reader": {"batch": reader.batch, "mode": reader.mode, "checks": reader.checks},
            "model": {"layers": list(model.layers), "boundary": model.boundary, "frozen_spec_layers": list(model.spec_layers),
                      "kv_ratio": model.kv_ratio, "spec_kv_source": model.spec_kv_source},
            "ddiff_probe": {"path": str(Path(a.ddiff_probe).resolve()), "sha256": T.file_sha256(a.ddiff_probe)},
            "t_load_s": time.perf_counter() - t0}
    if rt:
        meta["rt"] = {"variant": a.variant, "read_steps": list(read_steps), "e1": e1, "e2": e2,
                      "drift_max": PREREG_RT["drift_max"], "repair_heldout": rho_rec}
    (out / "run.json").write_text(json.dumps(meta, indent=1, default=str))
    log({"event": "start", "arm": a.arm, "mode": mode, "groups": len(groups), "rows": len(rows), "data_sha256": dsha,
         "perm_sha256": perm_sha, "init_sha256": init_sha, "ref_reused": reused, "masked_tokens_per_epoch": masked_per_epoch})

    def full_read(step):
        lps, _ = reader(hrows, lora, scale, f"heldout:{step}")
        rd = heldout_read(ho, lps, ref, ho_masks, dd, s_ho)
        tl, _ = reader(trows, lora, scale, f"train_subset:{step}")
        if rt:
            rd["train"] = train_read_rt(tr_sub, tl, ref)
            rd["drift"] = drift_of(rd)
            if rho_rows:
                rl, _ = reader(rho_rows, lora, scale, f"repair_ho:{step}")
                rd["repair_ho"] = repair_ho_read(rho_rows, rl, ref)
        else:
            rd["train"] = train_read(tr_sub, tl, ref, tr_masks, dd)
            rd["train"]["dose_zone"] = dose_zone(rd["train"]["train_D_diff"])
        rd["step"] = step
        return rd

    # step-0 reference check (REVIEW_ROUND1 B3): B == 0 -> c_r == 0 and c_full == 0 exactly on EVERY held-out row
    rd0 = full_read(0)
    bad = [(r["i"], r["c"], r["c_full"]) for r in rd0["rows"] if r["c"] != 0.0 or r["c_full"] != 0.0]
    if bad or len(rd0["rows"]) != len(hrows):
        raise SystemExit(f"step-0 reference check: {len(bad)} of {len(hrows)} held-out rows have c_r != 0 with B = 0 "
                         f"(first {bad[:5]})")
    if rt:
        if rd0["train"]["dP_full"] != 0.0 or any(x["dP_full"] != 0.0 for x in rd0.get("repair_ho", {}).get("rows", [])):
            raise SystemExit("step-0 reference check: train subset / repair held-out dP != 0 with B = 0")
    elif rd0["train"]["train_D"] != 0.0 or rd0["train"]["train_D_diff"] != 0.0:
        raise SystemExit("step-0 reference check: train subset D / D_diff != 0 with B = 0")
    nll0 = rd0["train"]["masked_nll"]["mean"]
    (out / "heldout-step-000000.json").write_text(json.dumps(rd0, indent=1, default=float))
    log({"event": "heldout_read", "step": 0, "D": rd0["heldout"]["D"], "D_diff": rd0["ddiff"]["D_diff"],
         "masked_nll": nll0, **rd0["style"]})
    step, cursor, epoch = 0, 0, 0
    gps, rpp = PREREG["groups_per_step"], PREREG["rows_per_pass"]
    drift = {}
    while step < steps_total:
        if cursor >= len(groups):
            cursor, epoch = 0, epoch + 1
        chunk = groups[cursor:cursor + gps]
        cursor += len(chunk)
        t_step = time.perf_counter()
        step_rows = [g[0] for g in chunk]  # positives only: negatives are never forwarded
        fns = [sft_diff_scale(r["mask"]) for r in step_rows]
        acc, loss, toks, masked = None, 0.0, 0, 0
        for b0 in range(0, len(step_rows), rpp):
            sub, subf = step_rows[b0:b0 + rpp], fns[b0:b0 + rpp]
            res = model.rows_grads(sub, lora, scale, subf)  # row_grads refuses comp_wkv; rows_grads carries it
            for r, fn, (grads, info) in zip(sub, subf, res):
                if info["route_flips_recompute"]:
                    raise SystemExit(f"router/replay mismatch on recompute (row {r['i']})")
                gt = T.lora_to_tensors(grads)
                acc = gt if acc is None else {k: (acc[k] + gt[k]).astype(np.float32) for k in acc}
                lp = np.asarray(info["logp"], np.float64)
                w = fn(None).astype(np.float64)
                loss += float(-(lp * w).sum())
                toks += len(lp)
                masked += int(r["mask"].sum())
        params = T.lora_to_tensors(lora)
        try:
            params, opt, st = T.clip_and_adam(params, acc, len(chunk), opt, lr=a.lr)
        except FloatingPointError as e:
            log({"event": "stop", "step": step, "reason": f"divergence: {e}"})
            raise SystemExit(f"divergence at step {step + 1}: {e}")
        lora = T.tensors_to_lora(params, model.layers, sites)
        step += 1
        log({"event": "step", "step": step, "epoch": epoch, "loss": loss / len(chunk), "grad_norm": st["grad_norm"],
             "clip_scale": st["clip_scale"], "tokens": toks, "masked_tokens": masked, "rows": len(step_rows),
             "groups": len(chunk), "t_step_s": time.perf_counter() - t_step, "peak_gb": mx.get_peak_memory() / 1e9,
             "bytes_read": block.STATS["bytes_read"], "t_read": block.STATS["t_read"]})
        pwr = None if a.no_power_check else power.midrun()
        if pwr:
            d = R0.save_ckpt(out, step, lora, opt, {"step": step, "power_stop": pwr}, _ArgsRT() if rt else _Args(),
                             base_identity)
            log({"event": "power_stop", "step": step, "reason": pwr, "ckpt": str(d)})
            raise SystemExit(f"power stop: {pwr}")
        if rt and (step in ckpt_steps or step == steps_total):
            d = R0.save_ckpt(out, step, lora, opt, {"step": step, "epoch": epoch, "init_sha256": init_sha, "arm": a.arm,
                                                    "variant": a.variant, "data_sha256": dsha, "mode": mode},
                             _ArgsRT(), base_identity)
            if step in read_steps or step == steps_total:
                rd = full_read(step)
                rd["train"]["masked_nll_drop"] = nll0 - rd["train"]["masked_nll"]["mean"]
                rd["train"]["masked_nll_step0"] = nll0
                drift[step] = rd["drift"]
                (out / f"heldout-step-{step:06d}.json").write_text(json.dumps(rd, indent=1, default=float))
                log({"event": "heldout_read", "step": step, "D": rd["heldout"]["D"], "D_diff": rd["ddiff"]["D_diff"],
                     "drift": rd["drift"], "masked_nll_drop": rd["train"]["masked_nll_drop"],
                     "repair_ho": {k: v for k, v in rd.get("repair_ho", {}).items() if k != "rows"},
                     **rd["style"], "ckpt": str(d)})
        elif step in ckpt_steps or step == steps_total:
            d = R0.save_ckpt(out, step, lora, opt, {"step": step, "epoch": epoch, "init_sha256": init_sha, "arm": a.arm,
                                                    "data_sha256": dsha, "mode": mode}, _Args(), base_identity)
            rd = full_read(step)
            rd["train"]["masked_nll_drop"] = nll0 - rd["train"]["masked_nll"]["mean"]
            rd["train"]["masked_nll_step0"] = nll0
            (out / f"heldout-step-{step:06d}.json").write_text(json.dumps(rd, indent=1, default=float))
            log({"event": "heldout_read", "step": step, "D": rd["heldout"]["D"], "p": rd["heldout"]["p_signflip"],
                 "D_diff": rd["ddiff"]["D_diff"], "p_diff": rd["ddiff"]["p_one_sided"],
                 "train_D": rd["train"]["train_D"], "train_D_diff": rd["train"]["train_D_diff"],
                 "dose_zone": rd["train"]["dose_zone"], "masked_nll_drop": rd["train"]["masked_nll_drop"],
                 **rd["style"], "ckpt": str(d)})
    jd = out / "ckpt" / f"step-{step:06d}"
    if rt and mode == "FULL":
        js, label, why = rt_judged(drift, e1, e2)
        jd = out / "ckpt" / f"step-{js:06d}"
        (out / "RT_JUDGED.json").write_text(json.dumps({"step": js, "label": label, "reason": why, "drift": drift,
                                                       "e1": e1, "e2": e2, "drift_max": PREREG_RT["drift_max"]}, indent=1))
        log({"event": "rt_judged", "step": js, "label": label, "reason": why})
    (out / "JUDGED").write_text(str(jd) + "\n")
    (out / mode).write_text(f"{mode} run: {step} steps\n")
    log({"event": "end", "step": step, "judged": str(jd), "mode": mode, "t_total_s": time.perf_counter() - t0})


class _Args:
    rank = PREREG["rank"]
    alpha = PREREG["alpha"]
    objective = "sft_diff"


class _ArgsRT:
    rank = PREREG_RT["rank"]
    alpha = PREREG_RT["alpha"]
    objective = "sft_full"


if __name__ == "__main__":
    main()
