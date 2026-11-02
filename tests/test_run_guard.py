"""GU1 (PLAN_C1_DOSE 7): tools/run_guard.sh attaches to the TRAINER pid under a with_gpu_lock-shaped wrapper, stays
attached, samples memory >= 3 times, and a planted step-time breach stops the run. RED reference: the old guard's
pattern ('[P]ython.*r0_train.py --round0') does not match a --capacity trainer at all (it exited "trainer gone" at once
for every c1 arm on 2026-11-01). Local processes (GUARD_EXEC=env), 1 s sampling; no GPU."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

TREE = Path(__file__).resolve().parent.parent
GUARD = TREE / "tools" / "run_guard.sh"

STUB = r'''
import json, os, sys, time
run, n, slow_at = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
open(run + "/trainer.pid", "w").write(str(os.getpid()))
for s in range(1, n + 1):
    t0 = time.time(); time.sleep(0.7)
    t = 5.0 if s == slow_at else time.time() - t0
    with open(run + "/log.jsonl", "a") as f:
        f.write(json.dumps({"event": "step", "step": s, "t_step_s": t}) + "\n")
open(run + "/FINISHED", "w").write("1")
'''
WRAP = r'''#!/bin/bash
# with_gpu_lock-shaped: own process group, the job as a child, TERM -> kill the job
"$@" &
job=$!
trap 'kill -TERM $job 2>/dev/null; wait $job; exit 143' TERM
wait $job
'''


def _start(tmp, n, slow_at, flag="--capacity"):
    run = tmp / "run"
    run.mkdir()
    (tmp / "r0_train.py").write_text(STUB)
    (tmp / "wrap.sh").write_text(WRAP)
    w = subprocess.Popen(["/bin/bash", str(tmp / "wrap.sh"), sys.executable, str(tmp / "r0_train.py"), flag,
                          str(run), str(n), str(slow_at)], start_new_session=True)
    return run, w


def _guard(tmp, run, wpid, ref):
    (tmp / "ref.json").write_text(json.dumps(ref))
    env = dict(os.environ, GUARD_EXEC="env", GUARD_PY=sys.executable, GUARD_INTERVAL="1", GUARD_ATTACH_S="20",
               GUARD_FREE_GB="0")
    return subprocess.run(["/bin/bash", str(GUARD), str(wpid), str(run), str(tmp / "ref.json")], env=env,
                          capture_output=True, text=True, timeout=120)


def test_guard_attaches_to_trainer_samples_and_detects_exit(tmp_path):
    run, w = _start(tmp_path, 8, 0)
    g = _guard(tmp_path, run, w.pid, {"step_time_limit_s": 60})
    w.wait(timeout=30)
    tp = (run / "trainer.pid").read_text()
    assert f"guard attached pid={tp} " in g.stdout and str(w.pid) != tp, g.stdout
    samples = [l for l in g.stdout.splitlines() if " sample n=" in l]
    assert len(samples) >= 3 and all(f"pid={tp}" in l for l in samples), g.stdout
    assert "trainer exited" in g.stdout and g.returncode == 0 and (run / "FINISHED").exists()


def test_planted_step_time_breach_stops_the_run(tmp_path):
    run, w = _start(tmp_path, 30, 3)
    g = _guard(tmp_path, run, w.pid, {"step_time_limit_s": 2.0})
    w.wait(timeout=30)
    assert g.returncode == 3 and "TRIGGER: step 3 took 5.0s" in g.stdout, g.stdout
    assert not (run / "FINISHED").exists()  # the trainer was stopped before its 30 steps
    tp = int((run / "trainer.pid").read_text())
    time.sleep(0.5)
    with pytest.raises(ProcessLookupError):
        os.kill(tp, 0)


def test_breach_between_samples_is_caught(tmp_path):
    """A slow step followed by fast steps inside one sample interval (the M5 real-chain run showed the latest-step-only
    check missing it): the guard checks every completed step."""
    run, w = _start(tmp_path, 30, 2)
    env_ref = {"step_time_limit_s": 2.0}
    (tmp_path / "ref.json").write_text(json.dumps(env_ref))
    env = dict(os.environ, GUARD_EXEC="env", GUARD_PY=sys.executable, GUARD_INTERVAL="4", GUARD_ATTACH_S="20",
               GUARD_FREE_GB="0")
    g = subprocess.run(["/bin/bash", str(GUARD), str(w.pid), str(run), str(tmp_path / "ref.json")], env=env,
                       capture_output=True, text=True, timeout=120)
    w.wait(timeout=30)
    assert g.returncode == 3 and "TRIGGER: step 2 took 5.0s" in g.stdout and not (run / "FINISHED").exists(), g.stdout


def test_wrapper_without_trainer_fails_closed(tmp_path):
    import threading
    w = subprocess.Popen(["/bin/bash", "-c", "sleep 3"], start_new_session=True)
    threading.Thread(target=w.wait, daemon=True).start()  # reap it, as its real parent (the launcher) would
    (tmp_path / "run").mkdir()
    g = _guard(tmp_path, tmp_path / "run", w.pid, {})
    assert g.returncode == 2 and "exited before a trainer appeared" in g.stdout, g.stdout


def test_red_reference_old_pattern_misses_a_capacity_trainer(tmp_path):
    """The old guard's liveness probe on the same stub: no match -> it would have printed 'trainer gone' at once."""
    run, w = _start(tmp_path, 6, 0)
    time.sleep(1.0)
    old = subprocess.run(["pgrep", "-f", "[P]ython.*r0_train.py --round0"], capture_output=True, text=True)
    new = subprocess.run(["pgrep", "-f", "r0_train.py"], capture_output=True, text=True)
    w.wait(timeout=30)
    assert old.returncode == 1 and new.returncode == 0
