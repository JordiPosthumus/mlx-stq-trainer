"""Pre-registered undelivered report from a round-0 run dir (delivery.json + log.jsonl). Read-only."""
import json, os, sys
from collections import defaultdict
R = os.path.expanduser(sys.argv[1])
rows = json.load(open(R + "/delivery.json"))["rows"]
ev = [json.loads(l) for l in open(R + "/log.jsonl")]
steps = [e for e in ev if e["event"] == "step"]
cls = lambda r: "positive" if r["role"] == "pos" else r["neg_class"]
out = {}
# 1. per class |w|-weighted dbar per span, counts, up/down on trained
by = defaultdict(list)
for r in rows:
    by[cls(r)].append(r)
for c, rs in sorted(by.items()):
    W = sum(abs(r["w"]) for r in rs)
    rec = {"rows": len(rs)}
    for sp in ("trained", "code", "full"):
        rec[f"wdbar_{sp}"] = sum(abs(r["w"]) * r[f"dbar_{sp}"] for r in rs) / W
        rec[f"mean_dbar_{sp}"] = sum(r[f"dbar_{sp}"] for r in rs) / len(rs)
    rec["trained_up"] = sum(r["dbar_trained"] > 0 for r in rs)
    rec["trained_down"] = sum(r["dbar_trained"] < 0 for r in rs)
    rec["trained_at_or_below_-0.015"] = sum(r["dbar_trained"] <= -0.015 for r in rs)
    out.setdefault("per_class", {})[c] = rec
# 2/3. hinge + mask saturation per class over training
hinge = defaultdict(lambda: [0, 0]); mfrac = defaultdict(list)
for e in steps:
    for c, v in e.get("neg_by_class", {}).items():
        hinge[c][0] += v["rows_hinged_off"]; hinge[c][1] += v["rows"]; mfrac[c].append(v["masked_frac"])
out["hinge_rows_off_per_class"] = {c: {"hinged_off": h[0], "row_steps": h[1], "frac": h[0] / max(h[1], 1)} for c, h in hinge.items()}
out["neg_mask_sat_per_class"] = {c: {"mean": sum(v) / len(v), "max": max(v), "steps_nonzero": sum(x > 0 for x in v)} for c, v in mfrac.items()}
sp = [e["sat_pos"] for e in steps]; sn = [e["sat_neg"] for e in steps]
out["pos_mask_sat"] = {"mean": sum(sp) / len(sp), "max": max(sp), "steps_nonzero": sum(x > 0 for x in sp)}
out["neg_mask_sat_all"] = {"mean": sum(sn) / len(sn), "max": max(sn), "steps_nonzero": sum(x > 0 for x in sn)}
out["neg_rows_hinged_off_total"] = sum(e["neg_rows_hinged_off"] for e in steps)
# 4. anchor
out["anchor"] = {"pos_rows_anchor_active_total": sum(e["pos_rows_anchor_active"] for e in steps),
                 "steps_with_anchor": sum(e["pos_rows_anchor_active"] > 0 for e in steps),
                 "term_anchor_max": max(e["term_anchor"] for e in steps)}
# 5. one-neg vs multi-neg groups (by task: group = task in delivery rows, file order)
grp = defaultdict(list)
for r in rows:
    grp[r["task"]].append(r)
for kind, pick in (("one_neg_groups", lambda g: sum(x["role"] == "neg" for x in g) == 1),
                   ("multi_neg_groups", lambda g: sum(x["role"] == "neg" for x in g) > 1)):
    gs = [g for g in grp.values() if pick(g)]
    pos = [x for g in gs for x in g if x["role"] == "pos"]; neg = [x for g in gs for x in g if x["role"] == "neg"]
    out[kind] = {"groups": len(gs), "pos_rows": len(pos), "neg_rows": len(neg),
                 "dbar_pos_trained": sum(x["dbar_trained"] for x in pos) / len(pos),
                 "dbar_neg_trained": sum(x["dbar_trained"] for x in neg) / len(neg),
                 "dbar_neg_code": sum(x["dbar_code"] for x in neg) / len(neg)}
print(json.dumps(out, indent=1))
