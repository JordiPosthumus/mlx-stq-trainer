"""Step-0 routing dump for the c1 capacity run (DESIGN_CAPACITY_RUN_v2 2; coordinator 2026-11-01 extension): the BASE
model's routed-expert usage at L36-39 on the kernel-optimization rows, forward only (Model.routing), no adapter.

Position mapping: Model.routing returns one route row per stream position p of input_ids[:-1]; position p produces the
logit for token p + 1, so supervised token j (offset from loss_start) is decided at p = loss_start - 1 + j. A row's
code span [a, b) is positions [loss_start - 1 + a, loss_start - 1 + b); its full answer is [loss_start - 1, S).
"Mass" = routed (token, slot) assignments: each position counts once for each of its top_k experts. The gate-weight
mass (the route weights the layer applied) is recorded alongside as *_w.

Outputs in --out:
  gate_mass.json   {layer: {"code": [384], "answer": [...], "prose": [...], "code_pos", "code_neg", "val_code",
                   "val_answer", "code_w", "answer_w"}}  - the input tools/select_experts.py reads
  task_code.json   {layer: {task: [384]}} train code counts per task (split-half stability)
  task_code_w.json the same with route-weight mass (PLAN_C1 S-off: select_experts --task-code task_code_w.json)
  report.json      per layer: n/% of experts covering 50/80/90/95/99% of code and answer mass, experts ever routed,
                   top-N selection (train code) with each expert's bit group, val (held-out) coverage, split-half
                   Jaccard, overlap with the pack's generic expert_usage.json, bit-group mix of selected vs all
  report.md        the table
  rows.jsonl       one line per routed row (row id, role, positions, seconds) - the dump's own receipt

  python tools/routing_dump.py --pack PACK --entries ROOT[,ROOT] --data round0.rows.jsonl --val round0-val.rows.jsonl
         --summary round0.summary.json --usage PACK_FULL/expert_usage.json --out DIR [--top-n 22] [--limit N]

The report half (--report-only DIR) recomputes report.json / report.md from a finished gate_mass.json + task_code.json
on any host (CPU, no pack): give --group-info (a JSON {layer: {"sizes": [...], "bpw": [...]}}, written by the dump).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

QS = (0.5, 0.8, 0.9, 0.95, 0.99)


# ------------------------------------------------------------------------------------------------- pure (CPU) report
def n_cover(counts, q):
    """Smallest number of experts whose (descending) counts cover fraction q of the total; 0 for an empty layer."""
    c = np.sort(np.asarray(counts, dtype=np.float64))[::-1]
    tot = c.sum()
    if tot <= 0:
        return 0
    cum = np.cumsum(c) / tot
    return int(np.searchsorted(cum, q - 1e-12) + 1)


def top_n(counts, n):
    """The n experts with the most mass, ties by expert id (stable)."""
    return sorted(int(e) for e in np.argsort(-np.asarray(counts, dtype=np.float64), kind="stable")[:n])


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / max(1, len(a | b))


def spearman(x, y):
    rx = np.argsort(np.argsort(np.asarray(x, dtype=np.float64), kind="stable"), kind="stable").astype(np.float64)
    ry = np.argsort(np.argsort(np.asarray(y, dtype=np.float64), kind="stable"), kind="stable").astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    d = np.sqrt((rx * rx).sum() * (ry * ry).sum())
    return float((rx * ry).sum() / d) if d > 0 else 0.0


def bit_group(sizes, e):
    """(group index, index inside the group) - the pack's contiguous rate groups (stq.expert_bank)."""
    for g, s in enumerate(sizes):
        if e < s:
            return g, e
        e -= s
    raise IndexError("expert id beyond the layer's groups")


def split_half(task_counts, n, reps=20, seed=20261101):
    """Mean / min Jaccard of the top-n sets of two random task halves (seeded)."""
    tasks = sorted(task_counts)
    if len(tasks) < 4:
        return None
    rng = random.Random(seed)
    js = []
    for _ in range(reps):
        t = tasks[:]
        rng.shuffle(t)
        h = len(t) // 2
        a = np.sum([task_counts[x] for x in t[:h]], axis=0)
        b = np.sum([task_counts[x] for x in t[h:]], axis=0)
        js.append(jaccard(top_n(a, n), top_n(b, n)))
    return {"mean": float(np.mean(js)), "min": float(np.min(js)), "reps": reps, "tasks": len(tasks)}


def layer_report(L, gm, task_code, n_sel, groups, usage=None):
    n_exp = len(gm["code"])
    code, ans = np.asarray(gm["code"], np.float64), np.asarray(gm["answer"], np.float64)
    r = {"experts": n_exp, "code_assignments": int(code.sum()), "answer_assignments": int(ans.sum())}
    for name, c in (("code", code), ("answer", ans), ("val_code", np.asarray(gm["val_code"], np.float64))):
        r[name] = {f"n{int(q * 100)}": n_cover(c, q) for q in QS}
        r[name].update({f"pct{int(q * 100)}": 100.0 * r[name][f"n{int(q * 100)}"] / n_exp for q in QS})
        r[name]["ever"] = int((c > 0).sum())
        r[name]["ever_pct"] = 100.0 * r[name]["ever"] / n_exp
    sel = top_n(code, n_sel)
    tot = max(code.sum(), 1e-30)
    vc = np.asarray(gm["val_code"], np.float64)
    r["selected"] = {"n": n_sel, "experts": sel, "train_code_covered": float(code[sel].sum() / tot),
                     "val_code_covered": float(vc[sel].sum() / max(vc.sum(), 1e-30)),
                     "val_top_n_jaccard": jaccard(sel, top_n(vc, n_sel))}
    r["selected"]["heldout_coverage_ratio"] = r["selected"]["val_code_covered"] / max(
        float(vc[top_n(vc, n_sel)].sum() / max(vc.sum(), 1e-30)), 1e-30)
    if groups is not None:
        sizes, bpw = groups["sizes"], groups["bpw"]
        r["bit_groups"] = {"sizes": sizes, "bpw": bpw}
        r["selected"]["bit_group"] = {str(e): {"g": bit_group(sizes, e)[0], "bpw": bpw[bit_group(sizes, e)[0]]}
                                      for e in sel}
        mix = [0] * len(sizes)
        for e in sel:
            mix[bit_group(sizes, e)[0]] += 1
        r["selected"]["group_mix"] = mix
        r["selected"]["mean_bpw"] = float(np.mean([bpw[bit_group(sizes, e)[0]] for e in sel])) if sel else None
        # mass share by group (code vs answer) - is code routed toward the low-bit experts?
        bounds = np.cumsum([0] + list(sizes))
        r["code_mass_by_group"] = [float(code[bounds[g]:bounds[g + 1]].sum() / tot) for g in range(len(sizes))]
    if task_code:
        r["split_half_jaccard"] = split_half({t: np.asarray(v, np.float64) for t, v in task_code.items()}, n_sel)
    if usage is not None:
        u = np.asarray(usage, np.float64)
        k = r["code"]["n50"]
        r["generic"] = {"source_tokens_assignments": int(u.sum()),
                        "spearman_code_vs_generic": spearman(code, u),
                        "spearman_answer_vs_generic": spearman(ans, u),
                        "generic_n50": n_cover(u, 0.5), "generic_n80": n_cover(u, 0.8),
                        f"jaccard_top{n_sel}": jaccard(sel, top_n(u, n_sel)),
                        "jaccard_top_code_n50": jaccard(top_n(code, k), top_n(u, k)),
                        "selected_generic_mass": float(u[sel].sum() / max(u.sum(), 1e-30)),
                        "selected_generic_rank": sorted(int(np.sum(u > u[e])) + 1 for e in sel),
                        "selected_in_generic_bottom_half": int(sum(np.sum(u > u[e]) >= n_exp // 2 for e in sel))}
        if groups is not None:  # id-space sanity: the pack assigned its bits by generic usage
            bounds = np.cumsum([0] + list(groups["sizes"]))
            r["generic"]["mean_usage_by_group"] = [float(u[bounds[g]:bounds[g + 1]].mean())
                                                   for g in range(len(groups["sizes"]))]
    return r


def build_report(gate_mass, task_code, n_sel, group_info, usage_json):
    usage = json.loads(Path(usage_json).read_text()) if usage_json else None
    rep = {"n_select": n_sel, "qs": list(QS), "layers": {}}
    if usage is not None:
        rep["generic_source"] = {k: v for k, v in usage.items() if k != "layers"}
        rep["generic_sha256"] = hashlib.sha256(Path(usage_json).read_bytes()).hexdigest()
    for L in sorted(gate_mass, key=int):
        rep["layers"][L] = layer_report(L, gate_mass[L], (task_code or {}).get(L), n_sel,
                                        (group_info or {}).get(L), usage["layers"][int(L)] if usage else None)
    return rep


def markdown(rep):
    qs = [int(q * 100) for q in rep["qs"]]
    out = ["| layer | span | " + " | ".join(f"n{q} (%)" for q in qs) + " | ever routed |", "|" + "---|" * (len(qs) + 3)]
    for L, r in rep["layers"].items():
        for span in ("code", "answer", "val_code"):
            s = r[span]
            out.append(f"| {L} | {span} | " + " | ".join(f"{s[f'n{q}']} ({s[f'pct{q}']:.1f}%)" for q in qs)
                       + f" | {s['ever']} ({s['ever_pct']:.1f}%) |")
    out += ["", f"| layer | top-{rep['n_select']} train-code mass | val-code mass (ratio to val's own top-n) | "
            "split-half Jaccard mean/min | group mix (bpw) | Spearman code~generic | top-n Jaccard vs generic | "
            "selected in generic bottom half |", "|---|---|---|---|---|---|---|---|"]
    for L, r in rep["layers"].items():
        s, g = r["selected"], r.get("generic", {})
        sh = r.get("split_half_jaccard") or {}
        mix = (", ".join(f"{m}@{b}" for m, b in zip(s.get("group_mix", []), r.get("bit_groups", {}).get("bpw", []))))
        out.append(f"| {L} | {s['train_code_covered']:.3f} | {s['val_code_covered']:.3f} ({s['heldout_coverage_ratio']:.3f}) | "
                   f"{sh.get('mean', float('nan')):.3f}/{sh.get('min', float('nan')):.3f} | {mix} | "
                   f"{g.get('spearman_code_vs_generic', float('nan')):.3f} | "
                   f"{g.get('jaccard_top' + str(rep['n_select']), float('nan')):.3f} | "
                   f"{g.get('selected_in_generic_bottom_half', '-')} |")
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------------------------------------- full depth (CPU spec)
def pick_cpu_rows(train_groups, val_groups, n_train=5, n_val=5):
    """The ~20-row full-depth sample: the first n_train train groups' positive + first negative, and the first n_val
    val tasks' first positive + first negative (deterministic, distinct tasks)."""
    out = []
    for split, groups, n in (("t", train_groups, n_train), ("v", val_groups, n_val)):
        seen = set()
        for g in groups:
            if len(seen) >= n:
                break
            if g[0]["task"] in seen:
                continue
            pos = next((r for r in g if r["role"] == "pos"), None)
            neg = next((r for r in g if r["role"] == "neg"), None)
            if pos is None or neg is None:
                continue
            seen.add(g[0]["task"])
            out += [(f"{split}{r['i']:04d}", split, r) for r in (pos, neg)]
    return out


def merge_routes(routes_dir, row_map, layers, n_exp):
    """gate_mass / task_code (routing_dump's format) from cpu_routes.py's routes_<key>.npz + the row map."""
    keys = ("code", "code_pos", "code_neg", "answer", "prose", "val_code", "val_answer")
    acc = {L: {k: np.zeros(n_exp) for k in keys + tuple(k + "_w" for k in keys)} for L in layers}
    task_code = {L: {} for L in layers}
    task_code_w = {L: {} for L in layers}
    for key, m in sorted(row_map.items()):
        z = np.load(Path(routes_dir) / f"routes_{key}.npz")
        S = int(m["S"])
        r = {"loss_start": m["loss_start"], "code_span": m["code_span"]}
        (clo, chi), (alo, ahi) = spans_of(r, S)
        for L in layers:
            ix, w = z[f"L{L}_idx"], z[f"L{L}_w"]
            if ix.shape[0] != S:
                raise SystemExit(f"{key} layer {L}: {ix.shape[0]} route rows != S {S}")
            A = acc[L]
            if m["split"] == "t":
                accumulate(A, "code", ix, w, clo, chi, n_exp)
                accumulate(A, "code_" + m["role"], ix, w, clo, chi, n_exp)
                accumulate(A, "answer", ix, w, alo, ahi, n_exp)
                accumulate(A, "prose", ix, w, alo, clo, n_exp)
                accumulate(A, "prose", ix, w, chi, ahi, n_exp)
                tc = task_code[L].setdefault(str(m["task"]), np.zeros(n_exp))
                tc += np.bincount(np.asarray(ix[clo:chi]).ravel().astype(np.int64), minlength=n_exp)[:n_exp]
                tw = task_code_w[L].setdefault(str(m["task"]), np.zeros(n_exp))
                tw += np.bincount(np.asarray(ix[clo:chi]).ravel().astype(np.int64),
                                  weights=np.asarray(w[clo:chi], np.float64).ravel(), minlength=n_exp)[:n_exp]
            else:
                accumulate(A, "val_code", ix, w, clo, chi, n_exp)
                accumulate(A, "val_answer", ix, w, alo, ahi, n_exp)
    gm = {str(L): {k: v.tolist() for k, v in acc[L].items()} for L in layers}
    tc = {str(L): {t: v.tolist() for t, v in task_code[L].items()} for L in layers}
    tcw = {str(L): {t: v.tolist() for t, v in task_code_w[L].items()} for L in layers}
    return gm, tc, tcw


def pack_group_info(pack, layers):
    from exl3_mlx import stq
    gi = {}
    for L in layers:
        cands = [Path(pack) / f"model-layer-{L:02d}.safetensors", Path(pack) / f"model-layer-{L}.safetensors"]
        path = str(next(c for c in cands if c.exists()))
        sizes = stq.layer_group_sizes(path, L)
        _, h = stq.st_header(path)
        gi[str(L)] = {"sizes": sizes, "bpw": [h[f"model.layers.{L}.mlp.switch_mlp.gate_proj.g{g}.trellis"]["shape"][-1]
                                              / 16 for g in range(len(sizes))]}
    return gi


# ------------------------------------------------------------------------------------------------- accumulation
def spans_of(r, S):
    """(code positions, answer positions) as [lo, hi) stream-position ranges, clipped to [0, S)."""
    ls = int(r["loss_start"])
    a0, b0 = r["code_span"]
    code = (max(0, ls - 1 + int(a0)), min(S, ls - 1 + int(b0)))
    ans = (max(0, ls - 1), S)
    return code, ans


def accumulate(acc, key, idx, w, lo, hi, n_exp):
    if hi <= lo:
        return
    ids = np.asarray(idx[lo:hi]).ravel().astype(np.int64)
    acc[key] += np.bincount(ids, minlength=n_exp)[:n_exp]
    acc[key + "_w"] += np.bincount(ids, weights=np.asarray(w[lo:hi], np.float64).ravel(), minlength=n_exp)[:n_exp]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack")
    ap.add_argument("--entries")
    ap.add_argument("--data")
    ap.add_argument("--val")
    ap.add_argument("--summary", default=None)
    ap.add_argument("--usage", default=None, help="the full pack's expert_usage.json (generic calibration usage)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--top-n", type=int, default=22)
    ap.add_argument("--limit", type=int, default=0, help="first N train rows + first N val rows (0 = all)")
    ap.add_argument("--row-cap", type=int, default=16384)
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--group-info", default=None)
    ap.add_argument("--make-cpu-rows", action="store_true",
                    help="write rows.npz + row_map.json + keys.txt (the ~20-row full-depth sample) into --out; no GPU")
    ap.add_argument("--from-routes", default=None, help="cpu_routes.py output dir: report layers 0-35 from it")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.make_cpu_rows or a.from_routes:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    if a.make_cpu_rows:
        import r0_train as R
        class NoEntries(dict):  # row picking needs no prefix entries (load_groups refuses rows without one)
            def get(self, k, d=None):
                return "-"
        tg = R.load_groups(a.data, NoEntries(), a.row_cap, a.summary)
        vg = R.load_groups(a.val, NoEntries(), a.row_cap, a.summary, val=True)
        picked = pick_cpu_rows(tg, vg)
        np.savez(out / "rows.npz", **{f"row_{k}": np.asarray(r["input_ids"][:-1], np.int64) for k, _, r in picked})
        rmap = {k: {"split": sp, "i": r["i"], "task": r["task"], "role": r["role"], "loss_start": r["loss_start"],
                    "code_span": list(r["code_span"]), "S": len(r["input_ids"]) - 1} for k, sp, r in picked}
        (out / "row_map.json").write_text(json.dumps(rmap, indent=1))
        (out / "keys.txt").write_text("\n".join(k for k, _, _ in picked) + "\n")
        print(f"{len(picked)} rows, {sum(m['S'] for m in rmap.values())} tokens -> {out}")
        return
    if a.from_routes:
        rmap = json.loads((out / "row_map.json").read_text())
        meta = json.loads((Path(a.from_routes) / "routes.json").read_text())
        layers = meta["layers"]
        gm, tc, tcw = merge_routes(a.from_routes, rmap, layers, 384)
        (out / "gate_mass.json").write_text(json.dumps(gm))
        (out / "task_code.json").write_text(json.dumps(tc))
        (out / "task_code_w.json").write_text(json.dumps(tcw))
        gi = pack_group_info(a.pack, layers)
        (out / "group_info.json").write_text(json.dumps(gi, indent=1))
        rep = build_report(gm, tc, a.top_n, gi, a.usage)
        rep["inputs"] = {"routes": a.from_routes, "routes_binding": {k: meta[k] for k in ("device", "torch", "model")
                                                                     if k in meta}, "rows": len(rmap)}
        (out / "report.json").write_text(json.dumps(rep, indent=1))
        (out / "report.md").write_text(markdown(rep))
        print(markdown(rep))
        return
    if a.report_only:
        gm = json.loads((out / "gate_mass.json").read_text())
        tc = json.loads((out / "task_code.json").read_text()) if (out / "task_code.json").exists() else None
        gi = json.loads(Path(a.group_info or out / "group_info.json").read_text())
        rep = build_report(gm, tc, a.top_n, gi, a.usage)
        (out / "report.json").write_text(json.dumps(rep, indent=1))
        (out / "report.md").write_text(markdown(rep))
        print(markdown(rep))
        return

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from exl3_mlx import stq, stqtrain as T
    import r0_train as R

    model = T.Model(a.pack)
    n_exp = int(model.cfg["n_routed_experts"])
    group_info = {}
    for L in model.layers:
        W = model.weights[L]
        _, h = stq.st_header(W.banks_path)
        group_info[str(L)] = {"sizes": list(W.group_sizes),
                              "bpw": [h[f"model.layers.{L}.mlp.switch_mlp.gate_proj.g{g}.trellis"]["shape"][-1] / 16
                                      for g in range(len(W.group_sizes))]}
    (out / "group_info.json").write_text(json.dumps(group_info, indent=1))
    idx = T.index_entries(*a.entries.split(","))
    train = [r for g in R.load_groups(a.data, idx, a.row_cap, a.summary) for r in g]
    val = [r for g in R.load_groups(a.val, idx, a.row_cap, a.summary, val=True) for r in g]
    if a.limit:
        train, val = train[:a.limit], val[:a.limit]
    missing = [r["i"] for r in train + val if r["entry"] is None or not r.get("code_span")]
    if missing:
        raise SystemExit(f"{len(missing)} rows lack an entry or a code_span (first {missing[:8]})")
    keys = ("code", "code_pos", "code_neg", "answer", "prose", "val_code", "val_answer")
    acc = {L: {k: np.zeros(n_exp) for k in keys + tuple(k + "_w" for k in keys)} for L in model.layers}
    task_code = {L: {} for L in model.layers}
    task_code_w = {L: {} for L in model.layers}
    lora = {L: {} for L in model.layers}
    t_start = time.perf_counter()
    with (out / "rows.jsonl").open("w") as rf:
        for split, rows in (("train", train), ("val", val)):
            for n, r in enumerate(rows):
                t0 = time.perf_counter()
                routes = model.routing(r, lora, 1.0)
                S = len(r["input_ids"]) - 1
                (clo, chi), (alo, ahi) = spans_of(r, S)
                for L, (ix, w) in routes.items():
                    if ix.shape[0] != S:
                        raise SystemExit(f"row {r['i']} layer {L}: {ix.shape[0]} route rows != S {S}")
                    A = acc[L]
                    if split == "train":
                        accumulate(A, "code", ix, w, clo, chi, n_exp)
                        accumulate(A, "code_" + r["role"], ix, w, clo, chi, n_exp)
                        accumulate(A, "answer", ix, w, alo, ahi, n_exp)
                        accumulate(A, "prose", ix, w, alo, clo, n_exp)
                        accumulate(A, "prose", ix, w, chi, ahi, n_exp)
                        tc = task_code[L].setdefault(str(r["task"]), np.zeros(n_exp))
                        tc += np.bincount(np.asarray(ix[clo:chi]).ravel().astype(np.int64), minlength=n_exp)[:n_exp]
                        tw = task_code_w[L].setdefault(str(r["task"]), np.zeros(n_exp))
                        tw += np.bincount(np.asarray(ix[clo:chi]).ravel().astype(np.int64),
                                          weights=np.asarray(w[clo:chi], np.float64).ravel(), minlength=n_exp)[:n_exp]
                    else:
                        accumulate(A, "val_code", ix, w, clo, chi, n_exp)
                        accumulate(A, "val_answer", ix, w, alo, ahi, n_exp)
                rf.write(json.dumps({"split": split, "i": r["i"], "role": r["role"], "task": r["task"], "S": S,
                                     "code": [clo, chi], "answer": [alo, ahi],
                                     "s": round(time.perf_counter() - t0, 3)}) + "\n")
                rf.flush()
                if n % 25 == 0:
                    print(f"[routing] {split} {n + 1}/{len(rows)} {time.perf_counter() - t_start:.0f}s", flush=True)
    gm = {str(L): {k: v.tolist() for k, v in acc[L].items()} for L in model.layers}
    tc = {str(L): {t: v.tolist() for t, v in task_code[L].items()} for L in model.layers}
    (out / "gate_mass.json").write_text(json.dumps(gm))
    (out / "task_code.json").write_text(json.dumps(tc))
    (out / "task_code_w.json").write_text(json.dumps({str(L): {t: v.tolist() for t, v in task_code_w[L].items()}
                                                      for L in model.layers}))
    rep = build_report(gm, tc, a.top_n, group_info, a.usage)
    rep["inputs"] = {"data": a.data, "val": a.val, "rows_train": len(train), "rows_val": len(val),
                     "gate_mass_sha256": hashlib.sha256((out / "gate_mass.json").read_bytes()).hexdigest(),
                     "seconds": round(time.perf_counter() - t_start, 1)}
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    (out / "report.md").write_text(markdown(rep))
    print(markdown(rep))


if __name__ == "__main__":
    main(sys.argv[1:])
