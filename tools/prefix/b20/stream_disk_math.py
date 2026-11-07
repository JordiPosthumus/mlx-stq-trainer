"""PLAN_B20 s13.8 disk math for streaming (Studio produces every remaining row; rolling delete running). exit 0 = ok."""
import shutil, json, sys
from pathlib import Path
B = Path.cwd()
free = shutil.disk_usage(Path.home()).free / 1e9
done = set(open(B / "done_s.txt").read().split()) | set(open(B / "done_m.txt").read().split())
keys = [l.strip() for l in open(B / "keys_all.txt") if l.strip()]
left = [k for k in keys if k not in done]
keep = set(open(B / "keep_trainsubset_keys.txt").read().split())
need = 12 * 2 * 0.15 + len([k for k in left if k in keep]) * 0.15 * 2 + 0.15 * 60
ok = free - need >= 25
print(json.dumps({"event": "stream_disk_math", "free_gb": round(free, 1), "rows_left": len(left), "need_gb": round(need, 1), "floor_plus_margin_gb": 25, "ok": ok}))
sys.exit(0 if ok else 1)
