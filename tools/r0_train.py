"""Round-0 training driver on a Mac (PLAN_ROUND0 section 2 + the round-0 agent's authoritative 14:20 edits; trainer core:
exl3_mlx.stqtrain).

  MLX_METAL_GPU_ARCH=applegpu_g16s tools/with_gpu_lock.sh r0 -- python tools/r0_train.py \
      --pack <pack-subset> --entries <entry root>[,<root>...] --data data/rft3-sft/round0.rows.jsonl \
      --val data/rft3-sft/round0-val.rows.jsonl --summary data/rft3-sft/round0.summary.json \
      --init <init.safetensors> --base-identity tools/base_identity_stq175.json --out <run dir> \
      [--neg-row-hinge 0.025 --pos-anchor 0.01 --pos-anchor-weight 1.0 --neg-code-span]   # round 0 sets all ON
  Smoke (cached entries, synthetic groups pos + 1 neg): --smoke-cache N --max-steps 2 --groups-per-step 2

Data (14:20): <rows>.jsonl + .meta.json, grouped per task as [pos, neg1(, neg2, neg3)]; meta: task, group, role, signed
weight, tokens, code_span ([a, b) offsets from loss_start, the final metal code block; null for positives). The legacy
round0.pairs.jsonl (even pos, odd neg) loads as groups of two. Step (D19): `--groups-per-step` groups (8), their rows
in data order, left fold, / groups in the step, clip 1.0, CPU Adam. Objective defaults = section 2 exactly (flags OFF).
Guards (abort only, never select): displacement (val positives' mean lbar < step-0 - 0.05, on all val tasks AND, with
--val-guard-tasks, again on that subset alone: either trips) and non-finite/divergence;
router/replay mismatch on recompute. Val = every solve x fail combination within each val task, mean-token lbar, no masks.
JUDGED CHECKPOINT = END OF EPOCH 1 (fixed in advance); epoch 2 optional, never judged.
Run layout: <out>/log.jsonl, <out>/ref/<row>.npy (per-token reference logpi, cached once), <out>/ckpt/step-NNNNNN/
{adapter/ (sushi-loadable), optimizer.safetensors, state.json}, <out>/JUDGED, <out>/export/ (the judged adapter)."""
import argparse
import hashlib
import json
import math
import os
import shutil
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
from exl3_mlx import block  # noqa: E402
from exl3_mlx import stqtrain as T  # noqa: E402
from exl3_mlx.precision import require_tier_a  # noqa: E402

DEFAULT_SITES = ("wq_a", "wq_b", "wkv", "wo_a", "wo_b", "w1", "w2", "w3")
ROUND0_DATA = __import__("re").compile(r"^round0(-val)?\.rows\.jsonl$")
# PLAN_ROUND0 section 2 + LOG (round-0 agent, 2026-10-31 14:5x): --round0 fills these and refuses any other value
ROUND0_PREREG = {"groups_per_step": 4, "neg_row_hinge": 0.025, "pos_anchor": 0.01, "pos_anchor_weight": 1.0,
                 "neg_code_span": True, "neg_mask_spans": True, "delivery_pos_min": 0.02, "delivery_neg_max": -0.015,
                 "undosed_max": 0.005, "displacement_every": 8}  # 8: PLAN_ROUND0 section 3 AMENDMENT (coordinator)
EOS = 1


def log(out, rec):
    rec = dict(rec, t=time.strftime("%Y-%m-%d %H:%M:%S"))
    with (out / "log.jsonl").open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


def _summary_sha(summary, path):
    """round0.summary.json "sha256": a string, or a dict keyed by the file-name suffix after 'round0'
    ('.rows.jsonl', '-val.rows.jsonl', ...)."""
    want = json.loads(Path(summary).read_text()).get("sha256")
    if isinstance(want, dict):
        name = Path(path).name
        hits = [v for k, v in want.items() if name.endswith(k) and name[:-len(k)].endswith("round0")]
        if len(hits) != 1:
            raise SystemExit(f"{summary}: no unique sha256 entry for {name} in {sorted(want)}")
        want = hits[0]
    return want


def load_groups(path, idx, row_cap, summary=None, val=False, pos_only_ok=False):
    """Rows + meta -> groups [[pos, neg, ...], ...] with every 14:20 loader assert. Legacy pairs files (no 'group' in
    meta) load as consecutive (pos, neg) groups. val=True (round0-val.rows.jsonl): weights are 0 and a task holds up to
    3 solves and 5 fails, so groups are per task, need >= 1 pos and >= 1 neg, and weight sign / group shape / code_span
    are not checked (val is mean-token lbar only)."""
    path = Path(path)
    raw = path.read_bytes()
    rows = [json.loads(l) for l in raw.decode().splitlines() if l.strip()]
    meta = json.loads(Path(str(path) + ".meta.json").read_text())
    meta = meta["rows"] if isinstance(meta, dict) else meta
    if len(meta) != len(rows):
        raise SystemExit(f"{path}: {len(rows)} rows / {len(meta)} meta entries")
    if summary is not None:
        want = _summary_sha(summary, path)
        got = hashlib.sha256(raw).hexdigest()
        if want != got:
            raise SystemExit(f"{path}: rows sha256 {got} != summary {want}")
    legacy = "group" not in meta[0]
    out, missing, groups = [], [], []
    for i, (r, m) in enumerate(zip(rows, meta)):
        role = ("pos" if i % 2 == 0 else "neg") if legacy else m.get("role")
        w = float(m["weight"])
        n = len(r["input_ids"]) - int(r["loss_start"])
        if m.get("role") != role or role not in ("pos", "neg") or (not val and ((w > 0) != (role == "pos") or w == 0)):
            raise SystemExit(f"{path} row {i}: role {m.get('role')} / weight {w} inconsistent")
        if len(r["input_ids"]) > row_cap:
            raise SystemExit(f"{path} row {i}: {len(r['input_ids'])} ids > row cap {row_cap}")
        if "tokens" in m and int(m["tokens"]) != n:
            raise SystemExit(f"{path} row {i}: meta tokens {m['tokens']} != len(input_ids) - loss_start = {n}")
        span = m.get("code_span")
        if not legacy and not val and role == "neg":
            if r["input_ids"][-1] == EOS:
                raise SystemExit(f"{path} row {i}: negative ends with EOS")
            if span is None or not (0 <= span[0] < span[1] <= n):
                raise SystemExit(f"{path} row {i}: negative code_span {span} not inside [0, {n})")
        key = T.tokens_hex(r["input_ids"][:-1])
        if span is not None and not (0 <= span[0] < span[1] <= n):
            raise SystemExit(f"{path} row {i}: code_span {span} not inside [0, {n})")
        mspans = m.get("neg_mask_spans")
        if mspans is not None and not val and role == "neg":
            if span is None or not mspans or any(not (span[0] <= x[0] < x[1] <= span[1]) for x in mspans):
                raise SystemExit(f"{path} row {i}: neg_mask_spans {mspans} not inside code_span {span}")
        row = {"i": i, "input_ids": r["input_ids"], "loss_start": int(r["loss_start"]), "weight": w, "role": role,
               "task": m.get("task"), "neg_class": m.get("neg_class"), "format_clean": m.get("format_clean"),
               "group": (i // 2) if legacy else (m.get("task") if val else int(m["group"])),
               "code_span": tuple(span) if span is not None else None,
               "mask_spans": [tuple(x) for x in mspans] if mspans else None, "entry": idx.get(key)}
        if row["entry"] is None:
            missing.append(i)
        out.append(row)
    for row in out:
        if not groups or groups[-1][0]["group"] != row["group"]:
            groups.append([row])
        else:
            groups[-1].append(row)
    if val:
        tasks = {}
        for row in out:
            tasks.setdefault(row["task"], []).append(row)
        groups = list(tasks.values())
        for g in groups:
            if not any(x["role"] == "pos" for x in g) or not any(x["role"] == "neg" for x in g):
                raise SystemExit(f"{path}: val task {g[0]['task']} needs >= 1 solve and >= 1 fail")
    for g in ([] if val else groups):
        lo = 0 if pos_only_ok else 1
        if g[0]["role"] != "pos" or not lo <= len(g) - 1 <= 3 or any(x["role"] != "neg" for x in g[1:]):
            raise SystemExit(f"{path}: group {g[0]['group']} is not one pos followed by {lo}-3 negs")
    if missing:
        raise SystemExit(f"{path}: {len(missing)} rows have no prefix entry (first {missing[:10]})")
    return groups


def smoke_groups(roots, n):
    ents = []
    for root in roots:
        for d in sorted(Path(root).iterdir()):
            if (d / "entry.json").exists():
                k = json.loads((d / "entry.json").read_text())["key"]
                ents.append((k["shape"][1], d, k["tokens_hex"]))
    ents.sort(key=lambda e: e[0])
    rows = []
    for j, (s, d, hx) in enumerate(ents[:n]):
        ids = np.frombuffer(bytes.fromhex(hx), dtype="<i8").tolist()  # S tokens; the row uses the S-1 entry prefix
        w = 1.0 if j % 2 == 0 else -1.0
        n_sup = len(ids) - len(ids) // 2
        rows.append({"i": j, "input_ids": ids, "loss_start": len(ids) // 2, "weight": w,
                     "role": "pos" if w > 0 else "neg", "task": f"smoke{j // 2}", "group": j // 2,
                     "code_span": None if w > 0 else (n_sup // 4, n_sup // 2), "entry": d})
    return [rows[i:i + 2] for i in range(0, len(rows) - 1, 2)]


def row_id(row):
    return hashlib.sha256((T.tokens_hex(row["input_ids"]) + f":{row['loss_start']}").encode()).hexdigest()[:20]


def reference_cache(model, rows, lora, out, ref_dir=None, chip=None):
    """Per-token reference logpi at lora_scale 0, computed ONCE per row and cached on disk (never recomputed).
    ref_dir (tools/r0_reference.py output) is reused for a row only when its sidecar says the same chip class as this
    host and the same entry receipt sha; anything else is recomputed here (cross-chip references would put chip
    noise into every Delta)."""
    d = out / "ref"
    d.mkdir(exist_ok=True)
    ref, reused = {}, 0
    for r in rows:
        f = d / f"{row_id(r)}.npy"
        if not f.exists() and ref_dir is not None:
            pre, side = Path(ref_dir) / f"{row_id(r)}.npy", Path(ref_dir) / f"{row_id(r)}.json"
            try:  # any doubt -> recompute: unreadable/corrupt sidecar or array, chip, entry sha, length
                sc = json.loads(side.read_text())
                esha = json.loads((Path(r["entry"]) / "entry.json").read_text()).get("sha256")
                arr = np.load(pre)
                n = len(r["input_ids"]) - r["loss_start"]
                ok = (sc.get("chip") == chip and chip is not None and sc.get("entry_sha256") == esha
                      and arr.dtype == np.float32 and arr.shape == (n,) and bool(np.isfinite(arr).all()))
            except Exception:  # noqa: BLE001
                ok = False
            if ok:
                np.save(f, arr)
                (d / f"{row_id(r)}.json").write_text(side.read_text())
                reused += 1
        if not f.exists():
            np.save(f, model.logprob(r, lora, 0.0).astype(np.float32))
        ref[row_id(r)] = np.load(f)
    ref["__reused__"] = reused
    return ref


def load_val_guard(path, val_groups):
    """--val-guard-tasks: one val task name per line ('#' comments and blank lines ignored). Every name must be a val
    task, no duplicates, non-empty. Returns the record logged in run.json (path, sha256, tasks)."""
    raw = Path(path).read_bytes()
    tasks = [x.strip() for x in raw.decode().splitlines() if x.strip() and not x.strip().startswith("#")]
    val_tasks = {r["task"] for g in val_groups for r in g}
    unknown = sorted(set(tasks) - val_tasks)
    if not tasks or unknown or len(set(tasks)) != len(tasks):
        raise SystemExit(f"--val-guard-tasks {path}: {len(tasks)} names, unknown {unknown[:5]}, "
                         f"{len(tasks) - len(set(tasks))} duplicates (need a non-empty subset of the val tasks)")
    return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "tasks": sorted(tasks),
            "n_tasks": len(tasks), "n_val_tasks": len(val_tasks)}


def _guard_groups(val_groups, guard):
    return [g for g in val_groups if g[0]["task"] in guard]


def val_eval(model, val_groups, lora, scale, guard=None):
    """Every solve x fail combination within each val task: own-pair accuracy and mean margin of mean-token lbar.
    guard (a set of val task names, --val-guard-tasks): the same statistics again on those tasks only, as <key>_guard
    (each row's lbar is computed once and shared)."""
    lbar = {}
    for g in val_groups:
        for r in g:
            lbar[row_id(r)] = float(np.mean(model.logprob(r, lora, scale), dtype=np.float64))
    res = _val_stats(val_groups, lbar)
    if guard is not None:
        res.update({f"{k}_guard": v for k, v in _val_stats(_guard_groups(val_groups, guard), lbar).items()})
    return res


def _val_stats(val_groups, lbar):
    by_task = {}
    for g in val_groups:
        for r in g:
            by_task.setdefault(r["task"], {"pos": [], "neg": []})[r["role"]].append(lbar[row_id(r)])
    pairs = [(p, q) for t in by_task.values() for p in t["pos"] for q in t["neg"]]
    pos = [x for t in by_task.values() for x in t["pos"]]
    allv = list(lbar.values())
    res = {"val_nll": float(-np.mean(allv)) if allv else float("nan"),  # mean over val rows of mean-token NLL
           "val_acc": float(np.mean([p > q for p, q in pairs])) if pairs else float("nan"),
           "val_margin": float(np.mean([p - q for p, q in pairs])) if pairs else float("nan"),
           "val_pos_lbar": float(np.mean(pos)) if pos else float("nan"), "val_pairs": len(pairs)}
    for tag, want in (("clean", True), ("dirty", False)):  # split by the negative's format_clean (REVIEW F6)
        sp = [(lbar[row_id(p)], lbar[row_id(q)]) for g in val_groups for p in g if p["role"] == "pos"
              for q in g if q["role"] == "neg" and bool(q.get("format_clean")) == want]
        res[f"val_acc_{tag}"] = float(np.mean([a > b for a, b in sp])) if sp else None
        res[f"val_margin_{tag}"] = float(np.mean([a - b for a, b in sp])) if sp else None
        res[f"val_pairs_{tag}"] = len(sp)
    return res


def val_pos_lbar(model, val_groups, lora, scale, guard=None):
    """The displacement guard alone: val positives' mean-token lbar (cheap, run every --displacement-every steps).
    Returns (all val tasks, guard tasks only or None)."""
    pos = {}
    for g in val_groups:
        for r in g:
            if r["role"] == "pos":
                pos[row_id(r)] = (g[0]["task"], float(np.mean(model.logprob(r, lora, scale), dtype=np.float64)))
    allv = [x for _, x in pos.values()]
    gv = None if guard is None else [x for t, x in pos.values() if t in guard]
    mean = lambda v: float(np.mean(v)) if v else float("nan")  # noqa: E731
    return mean(allv), (None if gv is None else mean(gv))


def displacement_stop(vp, vg, pos0, pos0_guard):
    """Abort-only displacement guard: all val tasks (as before) OR the --val-guard-tasks subset (strictly additive)."""
    if not math.isfinite(vp) or (vg is not None and not math.isfinite(vg)):
        return "divergence: non-finite val log-prob"
    if vp < pos0 - 0.05:
        return f"displacement: val positives' lbar {vp:.4f} < step-0 {pos0:.4f} - 0.05 (all val tasks)"
    if vg is not None and vg < pos0_guard - 0.05:
        return (f"displacement: val-guard-tasks positives' lbar {vg:.4f} < step-0 {pos0_guard:.4f} - 0.05 "
                f"(all val tasks {vp:.4f} vs {pos0:.4f})")
    return None


def trained_span(r, neg_code_span, neg_mask_spans):
    """The tokens the loss actually trained for this row: positives the full span; negatives the error-line mask spans
    (--neg-mask-spans), else the code span (--neg-code-span), else the full span."""
    n = len(r["input_ids"]) - r["loss_start"]
    if r["role"] == "neg" and neg_mask_spans and r.get("mask_spans"):
        return list(r["mask_spans"])
    if r["role"] == "neg" and neg_code_span and r.get("code_span"):
        return [tuple(r["code_span"])]
    return [(0, n)]


def delivery_pass(model, groups, lora, scale, ref, *, pos_min, neg_max, undosed_max, n_groups=0, decide="code",
                  neg_code_span=False, neg_mask_spans=False):
    """REVIEW F1: ONE forward pass at the judged weights over the training rows (the first n_groups groups when > 0,
    pre-registered), Delta-bar = mean_t(logpi - logpi_ref) on the SAME span definition for positives and negatives
    (code span; the full span is reported too). |w|-weighted class means. State:
      undosed     : max(|dbar_pos|, |dbar_neg|) < undosed_max (no capacity conclusion);
      delivered   : dbar_pos >= pos_min AND dbar_neg <= neg_max;
      undelivered : otherwise."""
    use = groups[:n_groups] if n_groups else groups
    per, sums = [], {"pos": [0.0, 0.0, 0.0, 0.0], "neg": [0.0, 0.0, 0.0, 0.0]}  # |w|-sums: code, full, w, trained
    for g in use:
        for r in g:
            lp = model.logprob(r, lora, scale).astype(np.float64)
            d = lp - ref[row_id(r)].astype(np.float64)
            full = float(d.mean())
            sp = r.get("code_span")
            code = float(d[sp[0]:sp[1]].mean()) if sp else None
            sel = np.zeros(d.size, bool)
            for a_, b_ in trained_span(r, neg_code_span, neg_mask_spans):
                sel[a_:b_] = True
            trained = float(d[sel].mean())
            per.append({"i": r["i"], "role": r["role"], "task": r["task"], "w": r["weight"], "neg_class": r.get("neg_class"),
                        "dbar_code": code, "dbar_trained": trained, "dbar_full": full})
            w = abs(r["weight"])
            acc = sums[r["role"]]
            acc[0] += w * (code if code is not None else float("nan"))
            acc[1] += w * full
            acc[2] += w
            acc[3] += w * trained
    mean = {k: (v[0] / v[2] if v[2] else None, v[1] / v[2] if v[2] else None, v[3] / v[2] if v[2] else None)
            for k, v in sums.items()}
    if decide not in ("code", "trained"):
        raise ValueError("delivery span must be 'code' or 'trained'")
    col = 0 if decide == "code" else 2
    dp, dn = mean["pos"][col], mean["neg"][col]
    if dp is None or dn is None or not (math.isfinite(dp) and math.isfinite(dn)):
        state = "unmeasurable (rows without a code span)"
    elif max(abs(dp), abs(dn)) < undosed_max:
        state = "undosed"
    elif dp >= pos_min and dn <= neg_max:
        state = "delivered"
    else:
        state = "undelivered"
    return {"state": state, "decided_on": decide, "dbar_pos_code": mean["pos"][0], "dbar_neg_code": mean["neg"][0],
            "dbar_pos_trained": mean["pos"][2], "dbar_neg_trained": mean["neg"][2], "dbar_pos_full": mean["pos"][1],
            "dbar_neg_full": mean["neg"][1], "thresholds": {"pos_min": pos_min, "neg_max": neg_max,
            "undosed_max": undosed_max}, "groups": len(use), "rows": per}


def save_ckpt(out, step, lora, opt, state, args, base_identity):
    d = out / "ckpt" / f"step-{step:06d}"
    d.mkdir(parents=True, exist_ok=False)
    T.export_adapter(lora, d / "adapter", rank=args.rank, alpha=args.alpha, base_identity=base_identity,
                     training={"step": step, "objective": args.objective, "run": str(out)})
    opt_t = {f"m.{k}": v for k, v in opt["m"].items()} | {f"v.{k}": v for k, v in opt["v"].items()}
    osha = T.save_tensors(opt_t, d / "optimizer.safetensors")
    (d / "state.json").write_text(json.dumps(dict(state, adam_t=opt["t"], optimizer_sha256=osha), indent=1))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--entries", required=True, help="comma-separated entry roots")
    ap.add_argument("--data")
    ap.add_argument("--val")
    ap.add_argument("--summary", help="round0.summary.json: the training rows' sha256 must match")
    ap.add_argument("--init", help="content-addressed LoRA init (safetensors); created if missing (--seed)")
    ap.add_argument("--base-identity", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--objective", choices=("gaw", "sft"), default="gaw")
    ap.add_argument("--sft-weight", type=float, default=1.0)
    ap.add_argument("--neg-row-hinge", type=float, default=None)
    ap.add_argument("--pos-anchor", type=float, default=None)
    ap.add_argument("--pos-anchor-weight", type=float, default=1.0)
    ap.add_argument("--neg-code-span", action="store_true")
    ap.add_argument("--neg-mask-spans", action="store_true",
                    help="negatives use only meta neg_mask_spans (inside the code span) for loss, masks and hinge")
    ap.add_argument("--sites", default=",".join(DEFAULT_SITES))
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--alpha", type=float, default=128.0)
    ap.add_argument("--seed", type=int, default=1031, help="LoRA init draw only (init_lora); recorded next to the init")
    ap.add_argument("--data-seed", type=int, default=None,
                    help="permute the TASK GROUPS once before epoch 1 (np.random.default_rng(N).permutation); row "
                         "order inside a group is kept; absent = file order (byte-identical)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--groups-per-step", "--pairs-per-step", dest="groups_per_step", type=int, default=None,
                    help="default 8; --round0 requires it explicitly (pre-registered; REVIEW F2 suggests 4)")
    ap.add_argument("--round0", action="store_true",
                    help="fail-closed round-0 preset (REVIEW F6): flags ON at the pre-registered values unless given, "
                         "and refuses without --summary, --producer dsv41-cpu, --groups-per-step, the delivery "
                         "thresholds, the grouped rows format and positives' code spans")
    ap.add_argument("--displacement-every", type=int, default=None,
                    help="val positives' lbar check every K steps (default 4; --round0 asserts 8)")
    ap.add_argument("--delivery-pos-min", type=float, default=None)
    ap.add_argument("--delivery-neg-max", type=float, default=None)
    ap.add_argument("--undosed-max", type=float, default=None)
    ap.add_argument("--delivery-groups", type=int, default=0, help="0 = every training group")
    ap.add_argument("--delivery-span", choices=("code", "trained"), default=None,
                    help="which span decides delivery (both are reported); pre-registered under --round0")
    ap.add_argument("--max-epochs", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=0,
                    help="0 (default, round-0 14:45): eval at step 0, mid-epoch and end of each epoch only")
    ap.add_argument("--row-cap", type=int, default=6144)
    ap.add_argument("--smoke-cache", type=int, default=0)
    ap.add_argument("--keep-attn-side", action="store_true",
                    help="keep q/window/core per row for the backward (+~1.6 GB per 3k row; skips a recompute)")
    ap.add_argument("--rows-per-pass", type=int, default=1,
                    help="layer-major sub-batch size inside a step (shares expert reads; per-row grads, same fold)")
    ap.add_argument("--attempt", default=os.environ.get("KFORGE_ATTEMPT", "0"))
    ap.add_argument("--ref-dir", default=None, help="precomputed scale-0 references (tools/r0_reference.py)")
    ap.add_argument("--no-power-check", action="store_true",
                    help="skip the laptop power preflight / mid-run stop (tests, desktops are already exempt)")
    ap.add_argument("--producer", default=None,
                    help="the ONE producer of the measurement (val) entries (round 0: dsv41-cpu); one binding")
    ap.add_argument("--val-binding", default=None, help="pin the val entries' binding_sha256")
    ap.add_argument("--val-guard-tasks", default=None,
                    help="file of val task names (one per line): the displacement guard ALSO runs on these tasks' "
                         "positives alone (abort if either trips) and every val metric is logged for them too "
                         "(<key>_guard); its sha256 goes in run.json; required under --round0")
    ap.add_argument("--train-bindings", default=None,
                    help="JSON list of {producer, binding_sha256, ...} allowed for TRAINING rows (several hosts); "
                         "default: training rows must match the val producer and binding")
    ap.add_argument("--no-entry-sha", action="store_true", help="skip the state.safetensors sha check (not for runs)")
    a = ap.parse_args()
    if not a.round0 and a.data and ROUND0_DATA.search(Path(a.data).name):
        raise SystemExit(f"{a.data} is round-0 data: it trains only under --round0 (REVIEW_ROUND0_DELTA N3)")
    if a.round0:
        missing = [n for n, v in (("--summary", a.summary), ("--val-binding", a.val_binding),
                                  ("--delivery-span", a.delivery_span),
                                  ("--val-guard-tasks", a.val_guard_tasks)) if v is None]
        if missing or a.producer != "dsv41-cpu" or a.objective != "gaw" or a.smoke_cache:
            raise SystemExit(f"--round0 refuses: missing {missing}, producer {a.producer!r} (need dsv41-cpu), "
                             f"objective {a.objective}, smoke {a.smoke_cache}")
        for k, want in ROUND0_PREREG.items():  # pre-registered (PLAN_ROUND0 section 2 + LOG): fill, never override
            have = getattr(a, k)
            if have is None or (k in ("neg_code_span", "neg_mask_spans") and have is False):
                setattr(a, k, want)
            elif have != want:
                raise SystemExit(f"--round0 refuses {k}={have!r}: pre-registered value is {want!r}")
    if a.groups_per_step is None:
        a.groups_per_step = 8
    for k, v in (("delivery_pos_min", 0.02), ("delivery_neg_max", -0.015), ("undosed_max", 0.005)):
        if getattr(a, k) is None:
            setattr(a, k, v)  # REVIEW F1's suggested values; --round0 requires them stated explicitly
    if a.delivery_span is None:
        a.delivery_span = "code"
    if a.displacement_every is None:
        a.displacement_every = 4
    flags_on = a.neg_row_hinge is not None or a.pos_anchor is not None or a.neg_code_span or a.neg_mask_spans
    if flags_on and a.objective != "gaw":
        raise SystemExit("--neg-row-hinge / --pos-anchor / --neg-code-span apply to --objective gaw only")
    tier = require_tier_a()
    if not a.no_power_check:
        why = power.preflight()
        if why:
            raise SystemExit(f"power preflight refuses: {why} (need AC >= 60 W; battery >= 20% or fast-charging)")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = benchlib.environment(TREE)
    roots = [Path(r) for r in a.entries.split(",")]
    sites = tuple(s for s in block.SITES if s in a.sites.split(","))
    base_identity = json.loads(Path(a.base_identity).read_text())["base_identity"]
    t0 = time.perf_counter()
    model = T.Model(a.pack, keep_attn_side=a.keep_attn_side) if a.keep_attn_side else T.Model(a.pack)
    if a.smoke_cache:
        groups = smoke_groups(roots, a.smoke_cache)
        val_groups = groups
    else:
        idx = T.index_entries(*roots)
        if a.round0 and Path(a.data).name.endswith(".pairs.jsonl"):
            raise SystemExit("--round0 refuses the legacy pairs format")
        groups = load_groups(a.data, idx, a.row_cap, a.summary, pos_only_ok=(a.objective == "sft"))
        val_groups = load_groups(a.val, idx, a.row_cap, a.summary, val=True)
        if a.round0:
            nospan = [r["i"] for g in groups for r in g if not r.get("code_span")]
            if nospan:
                raise SystemExit(f"--round0: {len(nospan)} training rows lack a code_span (delivery needs the same span "
                                 f"for positives and negatives; first {nospan[:8]})")
    vguard = load_val_guard(a.val_guard_tasks, val_groups) if a.val_guard_tasks else None
    guard = set(vguard["tasks"]) if vguard else None
    perm_info = None
    if a.data_seed is not None:
        perm = np.random.default_rng(a.data_seed).permutation(len(groups))
        groups = [groups[int(k)] for k in perm]
        perm_info = {"data_seed": a.data_seed, "perm_sha256": hashlib.sha256(perm.astype("<i8").tobytes()).hexdigest(),
                     "first_tasks": [g[0]["task"] for g in groups[:5]]}
    rows = [r for g in groups for r in g]
    train_used = sorted({str(r["entry"]) for g in groups for r in g})
    val_used = sorted({str(r["entry"]) for g in val_groups for r in g})
    if a.producer is None and not a.smoke_cache:
        raise SystemExit("--producer is required for a training run (round 0: dsv41-cpu)")
    bind_of = {}
    if a.producer is not None:
        vrec = T.verify_entries(val_used, a.producer, check_sha=not a.no_entry_sha, binding=a.val_binding)
        allowed = (json.loads(Path(a.train_bindings).read_text()) if a.train_bindings
                   else [{"producer": a.producer, "binding_sha256": vrec["binding_sha256"]}])
        trec = T.verify_training_entries(train_used, allowed, check_sha=not a.no_entry_sha)
        receipt = {"val": {k: v for k, v in vrec.items() if k != "per_entry"},
                   "train": {"mix": trec["mix"], "allowed": trec["allowed"]}}
        bind_of = {d: f"{r['producer']}@{(r['binding_sha256'] or '')[:12]}" for d, r in trec["per_entry"].items()}
    else:  # smoke on cached entries: report the producer(s), no single-producer requirement
        receipt = {"producers": sorted({json.loads((Path(u) / "entry.json").read_text()).get("producer")
                                        for u in train_used + val_used})}
    if a.init and Path(a.init).exists():
        side = Path(str(a.init) + ".json")
        if side.exists():
            rec = json.loads(side.read_text())
            if rec.get("seed") != a.seed or rec.get("rank") != a.rank:
                raise SystemExit(f"--init {a.init} was drawn with seed {rec.get('seed')} rank {rec.get('rank')}; this run "
                                 f"says --seed {a.seed} --rank {a.rank} (use a new --init path for a new seed)")
        lora = T.tensors_to_lora(T.load_tensors(a.init), model.layers, sites)
        init_sha = T.file_sha256(a.init)
    else:
        lora = T.init_lora(model.weights, model.layers, sites, a.rank, a.seed)
        init_path = Path(a.init) if a.init else out / "init.safetensors"
        init_sha = T.save_tensors(T.lora_to_tensors(lora), init_path)
        Path(str(init_path) + ".json").write_text(json.dumps({"seed": a.seed, "rank": a.rank, "sites": list(sites),
                                                              "sha256": init_sha, "drawn_by": "stqtrain.init_lora"}))
    scale = a.alpha / a.rank
    opt = T.new_opt(T.lora_to_tensors(lora))
    meta = {"env": env, "tier": tier, "args": vars(a), "init_sha256": init_sha, "entries": receipt,
            "groups": len(groups), "rows": len(rows),
            "val_groups": len(val_groups), "val_guard": vguard, "attempt": a.attempt,
            "t_load_s": time.perf_counter() - t0}
    (out / "run.json").write_text(json.dumps(meta, indent=1, default=str))
    log(out, {"event": "start", "groups": len(groups), "rows": len(rows), "val_groups": len(val_groups), "entries": receipt,
              "val_guard": {k: vguard[k] for k in ("sha256", "n_tasks", "n_val_tasks")} if vguard else None,
              "data_order": perm_info or {"data_seed": None, "order": "file"}, "seed": a.seed,
              "init_sha256": init_sha, "sites": sites, "flags": {"neg_row_hinge": a.neg_row_hinge,
              "pos_anchor": a.pos_anchor, "pos_anchor_weight": a.pos_anchor_weight, "neg_code_span": a.neg_code_span,
              "neg_mask_spans": a.neg_mask_spans, "groups_per_step": a.groups_per_step, "round0": a.round0,
              "delivery": {"pos_min": a.delivery_pos_min, "neg_max": a.delivery_neg_max, "undosed_max": a.undosed_max}},
              "os_build": env.get("os_build"), "arch": env.get("MLX_METAL_GPU_ARCH")})
    chip = (env.get("device") or {}).get("device_name")
    ref = reference_cache(model, rows, lora, out, a.ref_dir, chip) if a.objective == "gaw" else {"__reused__": 0}
    reused = ref.pop("__reused__")
    log(out, {"event": "reference_cached", "rows": len(ref), "reused_from_ref_dir": reused, "chip": chip})
    v0 = val_eval(model, val_groups, lora, scale, guard)
    log(out, {"event": "eval", "step": 0, **v0})
    pos0, pos0_guard = v0["val_pos_lbar"], v0.get("val_pos_lbar_guard")
    step, stop, judged, delivery = 0, None, None, None
    steps_per_epoch = math.ceil(len(groups) / a.groups_per_step)
    for epoch in range(a.max_epochs):
        for s0 in range(0, len(groups), a.groups_per_step):
            chunk = groups[s0:s0 + a.groups_per_step]
            t_step = time.perf_counter()
            st0, pr0 = dict(block.STATS), dict(block.PROF)
            acc, toks = None, 0
            terms = {"pos": 0.0, "neg": 0.0, "anchor": 0.0}
            sat = {"pos": [0, 0], "neg": [0, 0]}
            hinge_off = anchor_on = 0
            per_class = {}  # neg_class -> [rows hinged off, rows, masked tokens, span tokens]
            mix = {}
            pos_dbar = []
            step_rows = [x for g in chunk for x in g]
            fns = []
            for r in step_rows:
                n = len(r["input_ids"]) - r["loss_start"]
                if a.objective == "sft":
                    fn = T.sft_token_scale(n)
                elif flags_on:
                    neg = r["role"] == "neg"
                    if a.neg_mask_spans and neg and not r.get("mask_spans"):
                        raise SystemExit(f"--neg-mask-spans: training negative row {r['i']} has no neg_mask_spans")
                    fn = T.R0TokenScale(r["weight"], ref[row_id(r)],
                                        code_span=r["code_span"] if (a.neg_code_span and neg) else None,
                                        spans=r["mask_spans"] if (a.neg_mask_spans and neg) else None,
                                        neg_row_hinge=a.neg_row_hinge, pos_anchor=a.pos_anchor,
                                        anchor_w=a.pos_anchor_weight)
                else:
                    fn = T.gaw_token_scale(r["weight"], ref[row_id(r)])  # section 2 exactly (defaults)
                fns.append(fn)
            rpp = max(1, a.rows_per_pass)
            done_rows = []
            for b0 in range(0, len(step_rows), rpp):
                sub, subf = step_rows[b0:b0 + rpp], fns[b0:b0 + rpp]
                res = ([model.row_grads(sub[0], lora, scale, subf[0])] if rpp == 1
                       else model.rows_grads(sub, lora, scale, subf))
                done_rows += [(r, fn, gi) for r, fn, gi in zip(sub, subf, res)]
                for r, fn, (grads, info) in done_rows[-len(sub):]:
                    n = len(r["input_ids"]) - r["loss_start"]
                    bk = bind_of.get(str(r["entry"]), "unverified")
                    mix[bk] = mix.get(bk, 0) + 1
                    if info["route_flips_recompute"]:
                        stop = f"router/replay mismatch on recompute (row {r['i']}: {info['route_flips_recompute']} flips)"
                        break
                    g = T.lora_to_tensors(grads)
                    if a.objective == "sft":
                        g = {k: (v * np.float32(a.sft_weight)).astype(np.float32) for k, v in g.items()}
                    acc = g if acc is None else {k: (acc[k] + g[k]).astype(np.float32) for k in acc}  # left fold
                    logp = info["logp"]
                    if a.objective == "gaw":
                        ref_r = ref[row_id(r)].astype(np.float64)
                        span = r["code_span"] if (a.neg_code_span and r["role"] == "neg" and r["code_span"]) else (0, n)
                        m = np.zeros(n, bool)
                        cot = info["cot"]
                        if getattr(fn, "info", None):
                            fi = fn.info
                            if r["role"] == "neg":
                                c = per_class.setdefault(str(r.get("neg_class")), [0, 0, 0, 0])
                                c[0] += int(fi["hinge_off"])
                                c[1] += 1
                                c[2] += fi["masked"]
                                c[3] += fi["size"]
                            hinge_off += int(fi["hinge_off"])
                            anchor_on += int(fi["anchor_active"])
                            terms["anchor"] += fi["anchor_loss"]
                            sat[r["role"]][0] += fi["masked"]
                            sat[r["role"]][1] += fi["size"]
                            m = cot != 0
                            if fi["anchor_active"]:
                                m = (cot - np.float32(a.pos_anchor_weight / n)) != 0
                        else:
                            m = cot != 0
                            sat[r["role"]][0] += int((~m).sum())
                            sat[r["role"]][1] += int(m.size)
                        terms[r["role"]] += float(-(r["weight"] / T.C_GAW) * np.sum(logp[m], dtype=np.float64))
                        if r["role"] == "pos":  # pre-update train positive displacement (REVIEW F6)
                            pos_dbar.append(float(np.mean(logp.astype(np.float64) - ref_r)))
                    else:
                        terms[r["role"]] += float(-np.mean(logp, dtype=np.float64)) * a.sft_weight
                    toks += n
                if stop:
                    break
            if stop:
                break
            params = T.lora_to_tensors(lora)
            try:
                params, opt, st = T.clip_and_adam(params, acc, len(chunk), opt, lr=a.lr)
            except FloatingPointError as e:
                stop = f"divergence: {e}"
                break
            lora = T.tensors_to_lora(params, model.layers, sites)
            step += 1
            loss = (terms["pos"] + terms["neg"] + terms["anchor"]) / len(chunk)
            rec = {"event": "step", "step": step, "epoch": epoch, "loss": loss,
                   **{f"term_{k}": v / len(chunk) for k, v in terms.items()}, "grad_norm": st["grad_norm"],
                   "clip_scale": st["clip_scale"], "tokens": toks, "route_flips_recompute": 0,
                   "train_pos_dbar_preupdate": float(np.mean(pos_dbar)) if pos_dbar else None,
                   "producer_mix": mix,
                   "t_step_s": time.perf_counter() - t_step, "peak_gb": mx.get_peak_memory() / 1e9,
                   "t_expert_read_s": block.STATS["t_read"] - st0["t_read"],
                   "t_expert_decode_s": block.STATS["t_decode"] - st0["t_decode"],
                   "expert_gb_read": (block.STATS["bytes_read"] - st0["bytes_read"]) / 1e9,
                   "prof_s": {k: round(v - pr0.get(k, 0.0), 2) for k, v in block.PROF.items()}}
            if a.objective == "gaw":
                rec["sat_pos"] = sat["pos"][0] / max(sat["pos"][1], 1)  # positive tokens at ratio 2 (masked out)
                rec["sat_neg"] = sat["neg"][0] / max(sat["neg"][1], 1)  # negative tokens at 0.8 (masked out)
                rec["neg_rows_hinged_off"] = hinge_off
                rec["pos_rows_anchor_active"] = anchor_on
                rec["neg_by_class"] = {k: {"rows_hinged_off": v[0], "rows": v[1],
                                           "masked_frac": v[2] / max(v[3], 1)} for k, v in per_class.items()}
            log(out, rec)
            pwr = None if a.no_power_check else power.midrun()
            if pwr:  # stop cleanly with a checkpoint instead of dying on a flat battery
                d = save_ckpt(out, step, lora, opt, {"step": step, "epoch": epoch, "cursor": s0 + len(chunk),
                                                     "init_sha256": init_sha, "attempt": a.attempt,
                                                     "guard_tripped": f"power: {pwr}"}, a, base_identity)
                log(out, {"event": "power_stop", "step": step, "reason": pwr, "ckpt": str(d), "pmset": power.record()})
                stop = f"power: {pwr}"
                break
            end_of_epoch = s0 + a.groups_per_step >= len(groups)
            last = bool(a.max_steps and step >= a.max_steps)
            mid_epoch = (s0 // a.groups_per_step + 1) == max(1, steps_per_epoch // 2)
            full_eval = (a.eval_every and step % a.eval_every == 0) or mid_epoch or end_of_epoch or last
            if not full_eval and a.displacement_every and step % a.displacement_every == 0:
                vp, vg = val_pos_lbar(model, val_groups, lora, scale, guard)
                rec = {"event": "displacement_check", "step": step, "val_pos_lbar": vp, "step0": pos0}
                if guard is not None:
                    rec.update(val_pos_lbar_guard=vg, step0_guard=pos0_guard)
                log(out, rec)
                stop = displacement_stop(vp, vg, pos0, pos0_guard)
            if full_eval and not stop:
                v = val_eval(model, val_groups, lora, scale, guard)
                # guards FIRST: a tripped checkpoint is never judged (N2)
                stop = displacement_stop(v["val_pos_lbar"], v.get("val_pos_lbar_guard"), pos0, pos0_guard)
                d = save_ckpt(out, step, lora, opt, {"step": step, "epoch": epoch, "cursor": s0 + len(chunk),
                                                     "end_of_epoch": end_of_epoch, "init_sha256": init_sha,
                                                     "attempt": a.attempt, "guard_tripped": stop}, a, base_identity)
                is_judged = bool(end_of_epoch and epoch == 0 and not stop)
                if is_judged:
                    judged = d  # JUDGED = end of epoch 1, fixed in advance
                log(out, {"event": "eval", "step": step, "epoch": epoch, **v, "ckpt": str(d), "judged": is_judged,
                          "guard_tripped": stop, "pmset": None if a.no_power_check else power.record()})
                if is_judged and a.objective == "gaw":
                    delivery = delivery_pass(model, groups, lora, scale, ref, pos_min=a.delivery_pos_min,
                                             neg_max=a.delivery_neg_max, undosed_max=a.undosed_max,
                                             n_groups=a.delivery_groups, decide=a.delivery_span,
                                             neg_code_span=a.neg_code_span, neg_mask_spans=a.neg_mask_spans)
                    (out / "delivery.json").write_text(json.dumps(delivery, indent=1))
                    log(out, {"event": "delivery", "step": step, **{k: x for k, x in delivery.items() if k != "rows"}})
            if stop or last:
                break
        if stop or (a.max_steps and step >= a.max_steps):
            break
    final = out / "ckpt" / f"step-{step:06d}"
    if step > 0 and not final.exists():
        final = save_ckpt(out, step, lora, opt, {"step": step, "final": True, "init_sha256": init_sha,
                                                 "attempt": a.attempt}, a, base_identity)
    if judged is None and step > 0 and not stop and a.smoke_cache:
        judged = final  # smoke runs shorter than one epoch: their last checkpoint
    if stop and judged is None:  # N2: an aborted run judges nothing and exports nothing
        (out / "ABORTED").write_text(json.dumps({"stop": stop, "step": step}) + "\n")
    if judged is not None:
        (out / "JUDGED").write_text(str(judged) + "\n")
        exp = out / "export"
        if not exp.exists():
            shutil.copytree(judged / "adapter", exp)
    log(out, {"event": "done", "steps": step, "steps_per_epoch": steps_per_epoch, "stop": stop,
              "judged": str(judged) if judged else None, "t_total_s": time.perf_counter() - t0})
    if stop:
        sys.exit(f"stopped: {stop}")


if __name__ == "__main__":
    main()
