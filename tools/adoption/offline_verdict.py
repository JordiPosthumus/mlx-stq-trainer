"""PLAN_ROUND0B_v3.1 section 4 offline-gate verdict from the three arms' run dirs (A = 0b, C = label-randomised 0b,
B = round-0 GAW), pre-registered:
  1. (A) train D > 0 AND train D(A) > train D(B) at the end (true labels)
  2. (A) held-out sign-flip p <= 0.10 AND held-out D(A) > held-out D(C)          (criterion-2-only failure -> PROCEED, V4a)
  3. (A)'s median |dtheta|/lr at steps 1-2 within x2 of (B)'s
  4. everything finite; (A) not aborted, no guard trip at its last eval
  V4b: arm C's held-out sign-flip p (true labels) <= 0.10 -> STOP
  -> PASS | PROCEED (criterion 2 only) | STOP
  python offline_verdict.py <A dir> <C dir> <B dir> > verdict.json"""
import json
import math
import sys
from pathlib import Path

A, C, B = (Path(x) for x in sys.argv[1:4])


def load(d):
    log = [json.loads(l) for l in (d / "log.jsonl").read_text().splitlines()]
    return json.loads((d / "offline.json").read_text()), log


def upd12(log):
    v = [e["update_over_lr"]["median"] for e in log if e["event"] == "step" and e["step"] in (1, 2)
         and e.get("update_over_lr")]
    return sum(v) / len(v) if len(v) == 2 else float("nan")


def finite(*xs):
    return all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in xs)


ra, la = load(A)
rc, lc = load(C)
rb, lb = load(B)
dA, dB = ra["train_true"]["D"], rb["train_true"]["D"]
hA, hC = ra["heldout"]["D"], rc["heldout"]["D"]
pA, pC = ra["heldout"]["p_signflip"], rc["heldout"]["p_signflip"]
uA, uB = upd12(la), upd12(lb)
lastA = [e for e in la if e["event"] == "eval"][-1]
abortedA = (A / "ABORTED").exists() or (A / "INFRA_STOP.json").exists()
c1 = finite(dA, dB) and dA > 0 and dA > dB
c2 = finite(pA, hA, hC) and pA <= 0.10 and hA > hC
c3 = finite(uA, uB) and uB > 0 and 0.5 <= uA / uB <= 2.0
c4 = finite(dA, dB, hA, hC, pA, pC, uA, uB) and not abortedA and lastA.get("guard_tripped") is None
v4b = finite(pC) and pC <= 0.10
if not (c1 and c3 and c4):
    verdict = "STOP"
elif v4b:
    verdict = "STOP"
elif not c2:
    verdict = "PROCEED (criterion 2 only failed: V4a)"
else:
    verdict = "PASS"
out = {"verdict": verdict, "criteria": {"1_trainD": c1, "2_heldout": c2, "3_update_ratio": c3, "4_finite_guard": c4,
                                        "V4b_armC_heldout_p_le_0.10": v4b},
       "values": {"train_D_A": dA, "train_D_B": dB, "train_D_C_training_labels": rc["train_labels"]["D"],
                  "train_D_C_true": rc["train_true"]["D"], "heldout_D_A": hA, "heldout_D_C": hC,
                  "heldout_D_B": rb["heldout"]["D"], "heldout_p_A": pA, "heldout_p_C": pC,
                  "heldout_p_B": rb["heldout"]["p_signflip"], "update_over_lr_steps12_A": uA,
                  "update_over_lr_steps12_B": uB, "ratio_A_over_B": uA / uB if finite(uA, uB) and uB else None,
                  "A_last_eval_guard": lastA.get("guard_tripped"), "A_aborted": abortedA,
                  "train_D_incorrect_A": ra["train_true"]["D_incorrect"], "P_A": ra["train_true"]["P"],
                  "heldout_tasks": len(ra["heldout"]["task_D"])}}
print(json.dumps(out, indent=1))
