"""PLAN_B20 s14.15: step-112 dev40 greedy (Studio, sushi zig-out-b20) vs the Studio base greedy, original and with the
FROZEN autofix (tools/metal_autofix.py sha 6557be02...) applied to both (runs/autofix/report.py's run_rows/solved:
solve = correct and speedup >= TH; '+af' = an original solve OR its autofixed answer is a solve, timed). Labelled
UNVERIFIED-SERVING unless runs/r1-markers/B20_LAYERGATE holds a PASS line for the step-112 adapter's tag.
  b20_dev40_compare.py <b20 run suffix, e.g. B20-s112-dev40-g-studio> <layergate tag>"""
import json, sys
from pathlib import Path
K = Path.home() / "Documents/Codex/2026-10-12/can-we-create-a-new-experiments/kforge"
sys.path.insert(0, str(K / "runs/autofix"))
import report as R  # noqa: E402  (load/task_of/run_rows/solved/TH; its module-level code only reads the apply log)
run, tag = sys.argv[1], sys.argv[2]


def per_task(r):
    rows = R.run_rows(r)
    o, af = {}, {}
    for j, (s, a, m, t) in rows.items():
        task = R.task_of(j)
        o[task] = o.get(task, False) or R.solved(s)
        af[task] = af.get(task, False) or R.solved(s) or R.solved(t) or R.solved(a)
    return o, af


bo, baf = per_task("base-dev40-g-studio")
ao, aaf = per_task(run)
tasks = sorted(set(bo) & set(ao))
lg = (K / "runs/r1-markers/B20_LAYERGATE")
served = lg.exists() and any(l.split()[2:3] == [tag] and "PASS" in l for l in lg.read_text().splitlines() if l.strip())
lab = "" if served else "UNVERIFIED-SERVING "
res = {"label": lab.strip() or "SERVING-VERIFIED", "tasks": len(tasks), "TH": R.TH,
       "base_solves": sum(bo[t] for t in tasks), "b20_solves": sum(ao[t] for t in tasks),
       "base_af_solves": sum(baf[t] for t in tasks), "b20_af_solves": sum(aaf[t] for t in tasks),
       "af_up": sum(aaf[t] and not baf[t] for t in tasks), "af_down": sum(baf[t] and not aaf[t] for t in tasks)}
print(json.dumps(res))
print(f"{lab}dev40 greedy s112 (Studio, same host as base): solves base {res['base_solves']} vs B20 {res['b20_solves']}; "
      f"with frozen autofix: base+af {res['base_af_solves']} vs B20+af {res['b20_af_solves']} (up {res['af_up']} / down "
      f"{res['af_down']}; bar = base+autofix); {res['tasks']} tasks, solve = correct & >= {R.TH}x")
