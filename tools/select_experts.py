"""Routed-expert selection for the per-expert LoRA site `xexp` (port of dsv41-wide/sweep/select_experts.py with the
REVIEW_CAPACITY_RUN_2026-11-01 S4 fixes). Input: a gate-mass JSON {layer: {"code": [n_exp], "all": [n_exp], ...}}
(dsv41-wide probe_sweep --gate-mass-out, or tools/routing_dump.py). Output: {layer: [expert ids]} plus a report.

  --mode cum     smallest set covering --mass of the layer's code gate mass, clamped to [--min-frac, --max-frac] of
                 the experts (MoE-Sieve-style "top share"; NOT ESFT-Gate's p = 0.1 rule - label it so)
  --mode topn    the --n experts with the most code gate mass (per layer; --counts-from overrides n per layer)
  --mode random  uniformly random experts, seeded per layer; with --counts-from SEL.json the SAME per-layer counts as
                 that selection (the matched control; S4), else --n per layer
Report (stdout + --report): per layer the count, the code mass covered, and for random/--compare the overlap with
another selection and the code mass that selection covers.
  python tools/select_experts.py GATE_MASS.json OUT.json [--mode cum|topn|random] [--n 22] [--mass 0.5]
         [--min-frac 0.05] [--max-frac 0.25] [--counts-from SEL.json] [--compare SEL.json] [--seed 20261030]"""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np


def select(mass, mode="cum", n=8, target=0.5, min_frac=0.05, max_frac=0.25, key="code", seed=20261030, counts=None):
    """counts: {layer: k} per-layer sizes (topn / random); overrides n."""
    out = {}
    for layer, d in sorted(mass.items(), key=lambda kv: int(kv[0])):
        m = np.asarray(d[key], dtype=float)
        e = m.size
        if counts is not None and str(layer) not in counts:
            raise ValueError(f"--counts-from has no layer {layer}")
        k_layer = int(counts[str(layer)]) if counts is not None else n
        order = np.argsort(-m, kind="stable")
        if mode == "topn":
            pick = order[:k_layer]
        elif mode == "random":
            if not 0 <= k_layer <= e:
                raise ValueError(f"layer {layer}: count {k_layer} outside 0..{e}")
            pick = np.asarray(sorted(random.Random(seed + int(layer)).sample(range(e), k_layer)), dtype=int)
        elif mode == "cum":
            cum = np.cumsum(m[order]) / max(m.sum(), 1e-30)
            k = int(np.searchsorted(cum, target) + 1)
            k = max(int(np.ceil(min_frac * e)), min(k, int(np.floor(max_frac * e))))
            pick = order[:k]
        else:
            raise ValueError(mode)
        out[str(layer)] = sorted(int(x) for x in pick)
    return out


def group_tasks(path):
    """Tasks named in an offline group file ('<group id>\\t<task>...' per line, '#' comments; task column required)."""
    tasks = []
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 2 or not parts[1].strip():
            raise SystemExit(f"{path}: line without a task column: {line!r}")
        tasks.append(parts[1].strip())
    return tasks


def mass_from_task_code(task_code, keep=None, exclude=None):
    """{layer: {"code": [n_exp]}} summed over the train tasks of routing_dump's task_code.json, restricted to `keep`
    or minus `exclude` (task names); every named task must exist in task_code (no silent miss)."""
    out, used = {}, None
    for layer, per in task_code.items():
        names = set(per)
        for nm in (keep or []) + (exclude or []):
            if nm not in names:
                raise SystemExit(f"task {nm!r} not in task_code layer {layer}")
        use = sorted(t for t in names if (keep is None or t in keep) and (exclude is None or t not in exclude))
        if not use:
            raise SystemExit("group filter leaves no tasks")
        out[layer] = {"code": np.sum([np.asarray(per[t], dtype=float) for t in use], axis=0).tolist()}
        used = use
    return out, used


def report(mass, sel, compare=None, key="code"):
    rep = {}
    for layer, ids in sel.items():
        m = np.asarray(mass[layer][key], dtype=float)
        tot = max(m.sum(), 1e-30)
        r = {"experts": len(ids), "code_mass_covered": float(m[ids].sum() / tot)}
        if compare is not None:
            other = compare.get(layer, [])
            r["overlap_with_compare"] = len(set(ids) & set(other))
            r["compare_experts"] = len(other)
            r["compare_code_mass_covered"] = float(m[other].sum() / tot) if other else 0.0
        rep[layer] = r
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("gate_mass")
    ap.add_argument("out")
    ap.add_argument("--mode", choices=("cum", "topn", "random"), default="cum")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--mass", type=float, default=0.5)
    ap.add_argument("--min-frac", type=float, default=0.05)
    ap.add_argument("--max-frac", type=float, default=0.25)
    ap.add_argument("--counts-from", default=None, help="a selection JSON: use ITS per-layer counts (topn / random)")
    ap.add_argument("--compare", default=None, help="a selection JSON to report overlap / coverage against "
                                                     "(defaults to --counts-from)")
    ap.add_argument("--seed", type=int, default=20261030)
    ap.add_argument("--report", default=None)
    ap.add_argument("--task-code", default=None, help="routing_dump task_code.json: build the code mass from train "
                                                      "tasks instead of GATE_MASS's 'code' (with --groups / --exclude-groups)")
    ap.add_argument("--groups", default=None, help="offline group file: keep only these groups' tasks")
    ap.add_argument("--exclude-groups", default=None, help="offline group file: drop these groups' tasks")
    a = ap.parse_args(argv)
    mass = json.loads(Path(a.gate_mass).read_text())
    filt = None
    if a.groups or a.exclude_groups:
        if not a.task_code or (a.groups and a.exclude_groups):
            raise SystemExit("--groups / --exclude-groups need --task-code (and only one of them)")
        gf = a.groups or a.exclude_groups
        names = group_tasks(gf)
        tmass, used = mass_from_task_code(json.loads(Path(a.task_code).read_text()),
                                          keep=names if a.groups else None, exclude=names if a.exclude_groups else None)
        mass = {L: {**mass.get(L, {}), "code": tmass[L]["code"]} for L in tmass}
        filt = {"mode": "groups" if a.groups else "exclude_groups", "file": gf,
                "file_sha256": hashlib.sha256(Path(gf).read_bytes()).hexdigest(), "named_tasks": len(names),
                "tasks_used": len(used), "task_code_sha256": hashlib.sha256(Path(a.task_code).read_bytes()).hexdigest()}
    elif a.task_code:
        raise SystemExit("--task-code needs --groups or --exclude-groups")
    counts = None
    if a.counts_from:
        if a.mode == "cum":
            raise SystemExit("--counts-from applies to --mode topn / random")
        counts = {k: len(v) for k, v in json.loads(Path(a.counts_from).read_text()).items()}
    sel = select(mass, a.mode, a.n, a.mass, a.min_frac, a.max_frac, seed=a.seed, counts=counts)
    cmp_path = a.compare or a.counts_from
    rep = {"mode": a.mode, "gate_mass_sha256": hashlib.sha256(Path(a.gate_mass).read_bytes()).hexdigest(),
           "args": {k: v for k, v in vars(a).items() if k not in ("gate_mass", "out", "report")},
           "layers": report(mass, sel, json.loads(Path(cmp_path).read_text()) if cmp_path else None),
           "group_filter": filt}
    Path(a.out).write_text(json.dumps(sel, sort_keys=True))
    rep["selection_sha256"] = hashlib.sha256(Path(a.out).read_bytes()).hexdigest()
    if a.report:
        Path(a.report).write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep))


if __name__ == "__main__":
    main(sys.argv[1:])
