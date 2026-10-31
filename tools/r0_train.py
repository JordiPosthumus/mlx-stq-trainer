"""Round-0 training driver on a Mac (PLAN_ROUND0 section 2 + amendment 13:20; trainer core: exl3_mlx.stqtrain).

  MLX_METAL_GPU_ARCH=applegpu_g16s tools/with_gpu_lock.sh r0 -- python tools/r0_train.py \
      --pack <pack-subset> --entries <entry root>[,<root>...] --data data/rft3-sft/round0.pairs.jsonl \
      --val data/rft3-sft/round0-val.pairs.jsonl --init <init.safetensors> --base-identity tools/base_identity_stq175.json \
      --out <run dir> [--objective gaw] [--pairs-per-step 8] [--max-epochs 2] [--lr 1e-4]
  Smoke (cached entries, synthetic +-1 pairs): --smoke-cache N --max-steps 2 --pairs-per-step 2

Run layout: <out>/log.jsonl (one JSON per step / eval), <out>/ref/<row>.npy (cached per-token reference logpi),
<out>/ckpt/step-NNNNNN/{adapter/ (sushi-loadable: adapter_config.json + adapter.safetensors only), optimizer.safetensors,
state.json}, <out>/JUDGED -> the judged checkpoint, <out>/export/ (the judged adapter, for the M5 Max gates).
Stops: router/replay mismatch on recompute; non-finite grads or params; early stop (3 evals without val own-pair
accuracy gain >= 0.02 over the best); displacement (val positives' mean lbar < step-0 value - 0.05 nats/token)."""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

TREE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TREE / "src"))
sys.path.insert(0, str(TREE / "bench"))
import benchlib  # noqa: E402
from exl3_mlx import block  # noqa: E402
from exl3_mlx import stqtrain as T  # noqa: E402
from exl3_mlx.precision import require_tier_a  # noqa: E402

DEFAULT_SITES = ("wq_a", "wq_b", "wkv", "wo_a", "wo_b", "w1", "w2", "w3")


def log(out, rec):
    rec = dict(rec, t=time.strftime("%Y-%m-%d %H:%M:%S"))
    with (out / "log.jsonl").open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


def load_pairs(path, idx, row_cap, allow_missing=False):
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    meta = json.loads(Path(str(path) + ".meta.json").read_text())
    meta = meta["rows"] if isinstance(meta, dict) else meta
    if len(meta) != len(rows) or len(rows) % 2:
        raise SystemExit(f"{path}: {len(rows)} rows / {len(meta)} meta entries (need equal and even)")
    out, missing = [], []
    for i, (r, m) in enumerate(zip(rows, meta)):
        role = "pos" if i % 2 == 0 else "neg"
        w = float(m["weight"])
        if m.get("role") != role or (w > 0) != (role == "pos") or w == 0:
            raise SystemExit(f"{path} row {i}: role {m.get('role')} / weight {w} do not match position ({role})")
        if len(r["input_ids"]) > row_cap:
            raise SystemExit(f"{path} row {i}: {len(r['input_ids'])} ids > row cap {row_cap}")
        key = T.tokens_hex(r["input_ids"][:-1])
        if key not in idx:
            missing.append(i)
            continue
        out.append({"i": i, "input_ids": r["input_ids"], "loss_start": int(r["loss_start"]), "weight": w,
                    "role": role, "task": m.get("task"), "entry": idx[key]})
    if missing and not allow_missing:
        raise SystemExit(f"{path}: {len(missing)} rows have no prefix entry (first {missing[:10]})")
    return out, missing


def smoke_rows(roots, n):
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
        rows.append({"i": j, "input_ids": ids, "loss_start": len(ids) // 2, "weight": w,
                     "role": "pos" if w > 0 else "neg", "task": f"smoke{j // 2}", "entry": d})
    return rows


def row_id(row):
    return hashlib.sha256((T.tokens_hex(row["input_ids"]) + f":{row['loss_start']}").encode()).hexdigest()[:20]


def reference_cache(model, rows, lora, out):
    """Per-token reference logpi at lora_scale 0, computed ONCE per row and cached on disk (never recomputed)."""
    d = out / "ref"
    d.mkdir(exist_ok=True)
    ref = {}
    for r in rows:
        f = d / f"{row_id(r)}.npy"
        if not f.exists():
            np.save(f, model.logprob(r, lora, 0.0).astype(np.float32))
        ref[row_id(r)] = np.load(f)
    return ref


def val_eval(model, val, lora, scale):
    lbar = [float(np.mean(model.logprob(r, lora, scale))) for r in val]
    pos, neg = lbar[0::2], lbar[1::2]
    acc = float(np.mean([p > q for p, q in zip(pos, neg)]))
    margin = float(np.mean([p - q for p, q in zip(pos, neg)]))
    return {"val_acc": acc, "val_margin": margin, "val_pos_lbar": float(np.mean(pos)), "val_lbar": lbar}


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
    ap.add_argument("--init", help="content-addressed LoRA init (safetensors); created if missing (--seed)")
    ap.add_argument("--base-identity", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--objective", choices=("gaw", "sft"), default="gaw")
    ap.add_argument("--sft-weight", type=float, default=1.0)
    ap.add_argument("--sites", default=",".join(DEFAULT_SITES))
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--alpha", type=float, default=128.0)
    ap.add_argument("--seed", type=int, default=1031)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--pairs-per-step", type=int, default=8)
    ap.add_argument("--max-epochs", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=4)
    ap.add_argument("--row-cap", type=int, default=6144)
    ap.add_argument("--smoke-cache", type=int, default=0)
    ap.add_argument("--attempt", default=os.environ.get("KFORGE_ATTEMPT", "0"))
    a = ap.parse_args()
    tier = require_tier_a()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = benchlib.environment(TREE)
    roots = [Path(r) for r in a.entries.split(",")]
    sites = tuple(s for s in block.SITES if s in a.sites.split(","))
    base_identity = json.loads(Path(a.base_identity).read_text())["base_identity"]
    t0 = time.perf_counter()
    model = T.Model(a.pack)
    if a.smoke_cache:
        rows = smoke_rows(roots, a.smoke_cache)
        val = rows
    else:
        idx = T.index_entries(*roots)
        rows, _ = load_pairs(a.data, idx, a.row_cap)
        val, _ = load_pairs(a.val, idx, a.row_cap)
    if a.init and Path(a.init).exists():
        lora = T.tensors_to_lora(T.load_tensors(a.init), model.layers, sites)
        init_sha = T.file_sha256(a.init)
    else:
        lora = T.init_lora(model.weights, model.layers, sites, a.rank, a.seed)
        init_path = Path(a.init) if a.init else out / "init.safetensors"
        init_sha = T.save_tensors(T.lora_to_tensors(lora), init_path)
    scale = a.alpha / a.rank
    params = T.lora_to_tensors(lora)
    opt = T.new_opt(params)
    meta = {"env": env, "tier": tier, "args": vars(a), "init_sha256": init_sha, "rows": len(rows), "val_rows": len(val),
            "attempt": a.attempt, "t_load_s": time.perf_counter() - t0}
    (out / "run.json").write_text(json.dumps(meta, indent=1, default=str))
    log(out, {"event": "start", "rows": len(rows), "val": len(val), "init_sha256": init_sha, "sites": sites,
              "os_build": env.get("os_build"), "arch": env.get("MLX_METAL_GPU_ARCH")})
    ref = reference_cache(model, rows, lora, out) if a.objective == "gaw" else {}
    log(out, {"event": "reference_cached", "rows": len(ref)})
    v0 = val_eval(model, val, lora, scale)
    log(out, {"event": "eval", "step": 0, **{k: v for k, v in v0.items() if k != "val_lbar"}})
    best = {"acc": v0["val_acc"], "margin": v0["val_margin"], "step": 0, "dir": None}
    pos0 = v0["val_pos_lbar"]
    since_best, step, stop = 0, 0, None
    pairs = [(rows[i], rows[i + 1]) for i in range(0, len(rows), 2)]
    last_delta = {}
    steps_per_epoch = math.ceil(len(pairs) / a.pairs_per_step)
    for epoch in range(a.max_epochs):
        for s0 in range(0, len(pairs), a.pairs_per_step):
            chunk = pairs[s0:s0 + a.pairs_per_step]
            t_step = time.perf_counter()
            acc, terms, toks, masked, flips = None, {"pos": 0.0, "neg": 0.0}, 0, {"pos": [0, 0], "neg": [0, 0]}, 0
            for r in [x for p in chunk for x in p]:
                n = len(r["input_ids"]) - r["loss_start"]
                fn = T.gaw_token_scale(r["weight"], ref[row_id(r)]) if a.objective == "gaw" else T.sft_token_scale(n)
                grads, info = model.row_grads(r, lora, scale, fn)
                if info["route_flips_recompute"]:
                    stop = f"router/replay mismatch on recompute (row {r['i']}: {info['route_flips_recompute']} flips)"
                    break
                g = T.lora_to_tensors(grads)
                if a.objective == "sft":
                    g = {k: (v * np.float32(a.sft_weight)).astype(np.float32) for k, v in g.items()}
                acc = g if acc is None else {k: (acc[k] + g[k]).astype(np.float32) for k in acc}  # left fold
                logp = info["logp"]
                if a.objective == "gaw":
                    m = info["cot"] != 0
                    terms[r["role"]] += float(-(r["weight"] / T.C_GAW) * np.sum(logp[m], dtype=np.float64))
                    masked[r["role"]][0] += int((~m).sum())
                    masked[r["role"]][1] += int(m.size)
                    last_delta[row_id(r)] = float(np.mean(logp.astype(np.float64) - ref[row_id(r)]))
                else:
                    terms[r["role"]] += float(-np.mean(logp, dtype=np.float64)) * a.sft_weight
                toks += n
            if stop:
                break
            params = T.lora_to_tensors(lora)
            try:
                params, opt, st = T.clip_and_adam(params, acc, len(chunk), opt, lr=a.lr)
            except FloatingPointError as e:
                stop = str(e)
                break
            lora = T.tensors_to_lora(params, model.layers, sites)
            step += 1
            loss = (terms["pos"] + terms["neg"]) / len(chunk)
            rec = {"event": "step", "step": step, "epoch": epoch, "loss": loss, "term_pos": terms["pos"] / len(chunk),
                   "term_neg": terms["neg"] / len(chunk), "grad_norm": st["grad_norm"], "clip_scale": st["clip_scale"],
                   "tokens": toks, "route_flips_recompute": 0, "t_step_s": time.perf_counter() - t_step,
                   "peak_gb": mx.get_peak_memory() / 1e9}
            if a.objective == "gaw":
                rec["sat_pos"] = masked["pos"][0] / max(masked["pos"][1], 1)  # positive tokens at ratio 2 (masked out)
                rec["sat_neg"] = masked["neg"][0] / max(masked["neg"][1], 1)  # negative tokens at 0.8 (masked out)
            log(out, rec)
            if step % a.eval_every == 0 or (a.max_steps and step >= a.max_steps):
                v = val_eval(model, val, lora, scale)
                dm = None
                if a.objective == "gaw" and last_delta:  # training-pair advantage-weighted margin (latest visits)
                    num = sum(p["weight"] * last_delta.get(row_id(p), 0.0) - q["weight"] * last_delta.get(row_id(q), 0.0)
                              for p, q in pairs)
                    den = sum(abs(p["weight"]) + abs(q["weight"]) for p, q in pairs)
                    dm = num / den
                d = save_ckpt(out, step, lora, opt, {"step": step, "epoch": epoch, "cursor": s0 + len(chunk),
                                                     "init_sha256": init_sha, "attempt": a.attempt}, a, base_identity)
                gain = v["val_acc"] - best["acc"]
                if gain >= 0.02 or (best["dir"] is None and v["val_acc"] >= best["acc"]):
                    best = {"acc": v["val_acc"], "margin": v["val_margin"], "step": step, "dir": str(d)}
                    since_best = 0
                else:
                    since_best += 1
                log(out, {"event": "eval", "step": step, **{k: x for k, x in v.items() if k != "val_lbar"},
                          "delivery_margin": dm, "best_step": best["step"], "since_best": since_best, "ckpt": str(d)})
                if since_best >= 3:
                    stop = "early stop: 3 evals without val accuracy gain >= 0.02"
                elif v["val_pos_lbar"] < pos0 - 0.05:
                    stop = f"displacement: val positives' lbar {v['val_pos_lbar']:.4f} < step-0 {pos0:.4f} - 0.05"
            if stop or (a.max_steps and step >= a.max_steps):
                break
        if stop or (a.max_steps and step >= a.max_steps):
            break
    final = out / "ckpt" / f"step-{step:06d}"
    if not final.exists() and step > 0:
        final = save_ckpt(out, step, lora, opt, {"step": step, "final": True, "init_sha256": init_sha,
                                                 "attempt": a.attempt}, a, base_identity)
    # judged checkpoint: the end of the run (epoch 2) unless an early/displacement stop fired -> the best checkpoint
    judged = Path(best["dir"]) if (stop and stop.startswith(("early", "displacement")) and best["dir"]) else final
    if step > 0:
        (out / "JUDGED").write_text(str(judged) + "\n")
        exp = out / "export"
        if not exp.exists():
            import shutil
            shutil.copytree(judged / "adapter", exp)
    log(out, {"event": "done", "steps": step, "steps_per_epoch": steps_per_epoch, "stop": stop, "judged": str(judged),
              "t_total_s": time.perf_counter() - t0})
    if stop and not stop.startswith(("early", "displacement")):
        sys.exit(f"stopped: {stop}")


if __name__ == "__main__":
    main()
