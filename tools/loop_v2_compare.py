#!/usr/bin/env python3
"""V2 reading: sushi's `kld capture` fixtures (one per depth, from <dump>/prompts.jsonl) against the trainer's logits
(tools/loop_dump_logits.py): per depth, mean / p99 / max KL(trainer || sushi) per position and top-1 agreement. The
T = 1 row is the trainer-vs-sushi floor (stock: no loop parameter is read); T = 2 / 3 should sit near it.

    python tools/loop_v2_compare.py --dump runs/loop-v2 --sushi 1=<fixture T1> --sushi 2=<fixture T2> --sushi 3=<...>

A label with a suffix (2cd=<fixture>) reads the dump's T2cd/ (loop_dump_logits.py --loop-cd: LoopCD on).
"""
import argparse
import json
from pathlib import Path

import numpy as np


def log_softmax(z):
    z = z.astype(np.float64)
    m = z.max(axis=-1, keepdims=True)
    return z - m - np.log(np.exp(z - m).sum(axis=-1, keepdims=True))


def sushi_rows(fixture):
    """{prompt id: n x vocab f32} from a kld fixture (baseline.json's prompts, each dir's logits.f32)."""
    b = json.loads((Path(fixture) / "baseline.json").read_text())
    out = {}
    for p in b["prompts"]:
        raw = np.fromfile(Path(fixture) / p["dir"] / "logits.f32", dtype="<f4")
        out[str(p["id"])] = raw
    return out


def compare(dump, t, fixture):
    rows = sushi_rows(fixture)
    kls, top1, n_pos = [], [], 0
    for f in sorted((Path(dump) / f"T{t}").glob("*.f32")):
        pid = f.stem
        tr = np.fromfile(f, dtype="<f4")
        if pid not in rows:
            raise SystemExit(f"T{t}: sushi fixture {fixture} has no prompt {pid}")
        su = rows[pid]
        vocab = json.loads((Path(dump) / "meta.json").read_text())["vocab"]
        tr, su = tr.reshape(-1, vocab), su.reshape(-1, vocab)
        n = min(len(tr), len(su))
        lp_t, lp_s = log_softmax(tr[:n]), log_softmax(su[:n])
        kls.append((np.exp(lp_t) * (lp_t - lp_s)).sum(-1))
        top1.append(tr[:n].argmax(-1) == su[:n].argmax(-1))
        n_pos += n
    kl, t1 = np.concatenate(kls), np.concatenate(top1)
    return {"T": t, "positions": int(n_pos), "kld_mean": float(kl.mean()), "kld_p99": float(np.quantile(kl, 0.99)),
            "kld_max": float(kl.max()), "top1": float(t1.mean())}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dump", required=True)
    ap.add_argument("--sushi", action="append", required=True, help="T=<fixture dir> (or e.g. 2cd=<fixture dir>)")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    res = []
    for s in a.sushi:
        t, _, fx = s.partition("=")
        r = compare(a.dump, int(t) if t.isdigit() else t, fx)
        res.append(r)
        print(json.dumps(r), flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
