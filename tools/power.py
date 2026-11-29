"""Power checks for long MLX jobs on laptops (2026-10-31: Vejas ran on a 15 W charger at 7% battery). pmset-based.
  preflight(): refuse on battery, on an adapter below `min_watts`, or with battery < `min_pct` unless fast-charging.
  midrun():    a reason to stop at the next checkpoint when the Mac drops to battery or battery < `stop_pct`.
  record():    the pmset state for logs. Desktops (no battery) always pass."""
from __future__ import annotations

import re
import subprocess
import time


def _run(args):
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=10).stdout
    except Exception:  # noqa: BLE001
        return ""


def parse(batt: str, adapter: str) -> dict:
    on_ac = "AC Power" in batt
    m = re.search(r"(\d+)%;\s*([a-zA-Z ]+);", batt)
    pct = int(m.group(1)) if m else None
    state = m.group(2).strip() if m else None
    w = re.search(r"Wattage\s*=\s*(\d+)\s*W", adapter)
    return {"on_ac": on_ac, "battery_pct": pct, "battery_state": state, "has_battery": "InternalBattery" in batt,
            "adapter_watts": int(w.group(1)) if w else None}


def record() -> dict:
    return parse(_run(["pmset", "-g", "batt"]), _run(["pmset", "-g", "adapter"]))


def preflight(rec=None, *, min_watts=60, min_pct=20):
    """None when it is safe to start, else the refusal reason."""
    r = rec or record()
    if not r["has_battery"]:
        return None if r["on_ac"] or r["battery_pct"] is None else "no AC power"
    if not r["on_ac"]:
        return f"on battery ({r['battery_pct']}%)"
    if r["adapter_watts"] is not None and r["adapter_watts"] < min_watts:
        return f"AC adapter {r['adapter_watts']} W < {min_watts} W"
    fast = r["adapter_watts"] is not None and r["adapter_watts"] >= min_watts and (r["battery_state"] or "").startswith("charg")
    if r["battery_pct"] is not None and r["battery_pct"] < min_pct and not fast:
        return f"battery {r['battery_pct']}% < {min_pct}% and not fast-charging"
    return None


def midrun(rec=None, *, stop_pct=15, grace_s=None, rec_fn=None, sleep=time.sleep):
    """None while it is fine to continue, else the reason to stop at the next checkpoint.
    grace_s (env POWER_FLIP_GRACE_S, default 0): 2026-11-28, a 100 W adapter under a full-GPU step makes macOS flip to
    "Battery Power" for seconds at a time (AC 17:09:08, Batt 17:09:47, AC 17:10:48); a drop to battery only stops the
    run if it lasts grace_s (re-read every 10 s). A real unplug still stops it, and so does battery < stop_pct."""
    import os
    rf = rec_fn or record
    r = rec or rf()
    if not r["has_battery"]:
        return None
    if grace_s is None:
        grace_s = float(os.environ.get("POWER_FLIP_GRACE_S", "0") or 0)
    waited = 0.0
    while not r["on_ac"] and waited < grace_s and (r["battery_pct"] is None or r["battery_pct"] >= stop_pct):
        sleep(10)
        waited += 10
        r = rf()
    if not r["on_ac"]:
        return f"dropped to battery ({r['battery_pct']}%)" + (f" for {waited:.0f} s" if waited else "")
    if r["battery_pct"] is not None and r["battery_pct"] < stop_pct:
        return f"battery {r['battery_pct']}% < {stop_pct}%"
    return None


def recharge_pause(log, *, pause_pct=25, resume_pct=60, poll_s=60, max_s=6 * 3600, rec_fn=None, sleep=time.sleep):
    """2026-11-05: on AC the M5 Max's 94 W adapter does not cover a full-GPU fp32 training step (84% -> 17% over ~10 h
    of b20-main, then a power stop at 14%). Between steps: when on AC with battery < pause_pct, wait (GPU idle) until
    battery >= resume_pct, the Mac drops to battery, or max_s passes; midrun() then decides as before. Returns the
    seconds paused (0.0 when no pause)."""
    rf = rec_fn or record
    r = rf()
    if not r["has_battery"] or not r["on_ac"] or r["battery_pct"] is None or r["battery_pct"] >= pause_pct:
        return 0.0
    t0 = time.time()
    log({"event": "power_pause", "battery_pct": r["battery_pct"], "adapter_watts": r["adapter_watts"],
         "resume_pct": resume_pct})
    while True:
        sleep(poll_s)
        r = rf()
        if not r["on_ac"] or r["battery_pct"] is None or r["battery_pct"] >= resume_pct or time.time() - t0 > max_s:
            break
    waited = time.time() - t0
    log({"event": "power_resume", "battery_pct": r["battery_pct"], "on_ac": r["on_ac"], "paused_s": waited})
    return waited
