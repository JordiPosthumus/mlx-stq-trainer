
import json, os, sys, time
run, n, slow_at = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
os.makedirs(run, exist_ok=True)
open(run + "/trainer.pid", "w").write(str(os.getpid()))
for s in range(1, n + 1):
    t0 = time.time(); time.sleep(0.7)
    t = 5.0 if s == slow_at else time.time() - t0
    with open(run + "/log.jsonl", "a") as f:
        f.write(json.dumps({"event": "step", "step": s, "t_step_s": t}) + "\n")
open(run + "/FINISHED", "w").write("1")
