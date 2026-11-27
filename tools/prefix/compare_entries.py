"""Compare prefix entries of the same rows from two cache dirs (different producers/hosts): bytes and per-token
relative L2 of h (and kv0/kv1), pooled over the common rows. Read-only.

  python compare_entries.py DIR_REF DIR_OTHER [--out result.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from exl3_mlx.prefix.writer import load_safetensors  # noqa: E402


def bf16(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)


def per_token_rel(a, b):
    a = a.reshape(a.shape[1], -1).astype(np.float64)
    b = b.reshape(b.shape[1], -1).astype(np.float64)
    return np.linalg.norm(b - a, axis=1) / np.maximum(np.linalg.norm(a, axis=1), 1e-30)


def stats(x):
    if not len(x):
        return None
    return {"median": float(np.median(x)), "mean": float(np.mean(x)), "p99": float(np.quantile(x, 0.99)),
            "max": float(np.max(x)), "n": int(len(x))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("other")
    ap.add_argument("--out")
    a = ap.parse_args()
    ref, oth = Path(a.ref).expanduser(), Path(a.other).expanduser()
    common = sorted(p.parent.name for p in ref.glob("*/entry.json") if (oth / p.parent.name / "entry.json").exists())
    pooled = {"h": [], "kv0": [], "kv1": []}
    rows = {}
    for e in common:
        ra, rb = json.loads((ref / e / "entry.json").read_text()), json.loads((oth / e / "entry.json").read_text())
        r = {"S": ra["key"]["shape"][1], "identical_state": ra["sha256"] == rb["sha256"],
             "ref": {k: ra.get(k) for k in ("producer", "producer_class", "binding_sha256", "group_size")},
             "other": {k: rb.get(k) for k in ("producer", "producer_class", "binding_sha256", "group_size")}}
        if not r["identical_state"]:
            A, B = load_safetensors(ref / e / "state.safetensors"), load_safetensors(oth / e / "state.safetensors")
            for k in ("h", "kv0", "kv1"):
                if A[k].size and A[k].shape == B[k].shape:
                    rel = per_token_rel(bf16(A[k]), bf16(B[k]))
                    pooled[k].append(rel)
                    r[k] = stats(rel)
                    r[k]["frac_elems_differ"] = float((A[k] != B[k]).mean())
            r["kv3_equal"] = bool(np.array_equal(A["kv3"], B["kv3"]))
            r["pre_max_abs"] = float(np.abs(A["pre"] - B["pre"]).max())
        rows[e[:12]] = r
    res = {"ref": str(ref), "other": str(oth), "common_rows": len(common),
           "identical_rows": sum(r["identical_state"] for r in rows.values()),
           "pooled": {k: stats(np.concatenate(v)) if v else None for k, v in pooled.items()}, "rows": rows}
    txt = json.dumps(res, indent=1)
    if a.out:
        Path(a.out).write_text(txt)
    print(json.dumps({k: res[k] for k in ("common_rows", "identical_rows", "pooled")}, indent=1))


if __name__ == "__main__":
    main()
