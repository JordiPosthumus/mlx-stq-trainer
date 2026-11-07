"""PLAN_B20 judged verdict at step 112 (s10 + s14.2, s14.5). argv: <heldout-step-000112.json> <ddiff.json (A/B/C)>.
DELIVERED_HO: D_diff(40) > 0 and one-sided p < 0.0167 AND D_diff(32 non-idiom) > 0.
COMPILE-IDIOM ONLY: D_diff(40) p < 0.0167 and D_diff(32) <= 0.  SUGGESTIVE ONLY: 0.0167 <= p < 0.05.  NULL otherwise.
Reported beside it: t, one-sided bound, classic D (40/32), the dose zone, style, and the A/B/C D_diff t band."""
import json, math, sys
r = json.load(open(sys.argv[1]))
sp = r.get("idiom_split", {})
a40, a32 = sp.get("all", {}).get("D_diff", {}), sp.get("non_idiom_32", {}).get("D_diff", {})
d40, p40 = a40.get("mean", r["ddiff"]["D_diff"]), a40.get("p_signflip", r["ddiff"]["p_one_sided"])
d32 = a32.get("mean", float("nan"))
if d40 > 0 and p40 < 0.0167 and d32 > 0:
    lab = "DELIVERED_HO"
elif d40 > 0 and p40 < 0.0167:
    lab = "COMPILE-IDIOM ONLY"
elif d40 > 0 and p40 < 0.05:
    lab = "SUGGESTIVE ONLY"
else:
    lab = "NULL (closes this recipe, not O1)"
band = {}
try:
    dd = json.load(open(sys.argv[2]))
    for k, v in dd.get("adapters", {}).items():
        x = v.get("ddiff", {})
        if v.get("status") == "done" and k != "base":
            band[k] = round(x.get("D_diff", float("nan")), 4)
except Exception as e:  # noqa: BLE001
    band = {"error": str(e)}
tr = r["train"]
out = {"label": lab, "D_diff40": d40, "p40": p40, "t40": a40.get("t"), "UB90_40": a40.get("UB90"), "D_diff32": d32,
       "p32": a32.get("p_signflip"), "t32": a32.get("t"), "D40": sp.get("all", {}).get("D", {}).get("mean", r["heldout"]["D"]),
       "D32": sp.get("non_idiom_32", {}).get("D", {}).get("mean"), "dose_zone": tr.get("dose_zone"),
       "train_D_diff": tr.get("train_D_diff"), "dP_prose": r["style"]["dP_prose"], "dP_code": r["style"]["dP_code"],
       "ABC_D_diff": band}
print(json.dumps(out))
print(f"step 112 JUDGED: {lab}; D_diff40 {d40:+.4f} (p {p40:.3f}, t {a40.get('t', float('nan')):.2f}); D_diff32 {d32:+.4f}; "
      f"zone {tr.get('dose_zone')}; A/B/C D_diff {band}")
