"""Print one line per notable event of a round-0 run (+ the latest memwatch MEM/swap). Read-only.
  python r0_events.py <run dir>"""
import json, os, sys
R = os.path.expanduser(sys.argv[1])
mem = "[mem ?]"
try:
    mw = open(R + ".memwatch.log").read().splitlines()[-1].split()
    mem = f"[topMEM {mw[10]} swap {mw[2]}MB filecache {mw[4]}MB]"
except Exception:
    pass
for l in open(R + "/log.jsonl"):
    e = json.loads(l); k = e["event"]
    if k == "eval":
        print("EVAL step", e["step"], "acc", repr(e["val_acc"]), "margin", repr(e["val_margin"]), "pos_lbar", repr(e["val_pos_lbar"]),
              "| guard acc", repr(e.get("val_acc_guard")), "margin", repr(e.get("val_margin_guard")), "pos_lbar", repr(e.get("val_pos_lbar_guard")),
              "| judged", e.get("judged"), "tripped", e.get("guard_tripped"))
    elif k == "displacement_check":
        print("PROBE step", e["step"], "pos_lbar", round(e["val_pos_lbar"], 5), "thr", round(e["step0"] - 0.05, 5),
              "| guard", round(e.get("val_pos_lbar_guard", float("nan")), 5), "thr", round(e.get("step0_guard", float("nan")) - 0.05, 5))
    elif k == "step":
        print("STEP", e["step"], "loss", round(e["loss"], 5), "gnorm", round(e["grad_norm"], 4), "t", round(e["t_step_s"], 1),
              "peak_gb", round(e["peak_gb"], 1), "read_s", round(e["t_expert_read_s"], 1), "flips", e["route_flips_recompute"])
    elif k in ("delivery", "power_stop", "done"):
        print(k.upper(), json.dumps({x: e.get(x) for x in ("step", "state", "decided_on", "dbar_pos_trained", "dbar_neg_trained",
                                                            "stop", "judged", "steps", "reason", "t_total_s")}))
for f in ("JUDGED", "ABORTED"):
    if os.path.exists(R + "/" + f):
        print("FILE", f, open(R + "/" + f).read().strip())
print("MEMNOW", mem)
