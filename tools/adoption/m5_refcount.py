import json, hashlib, sys, os
H = os.path.expanduser("~/kforge-mlxtrainer"); sys.path.insert(0, H + "/tree-r0pin/src")
from exl3_mlx import stqtrain as T
rows = [json.loads(l) for l in open(H + "/r0data-frozen/round0.rows.jsonl") if l.strip()]
g, c, ok = {}, {}, 0
for r in rows:
    rid = hashlib.sha256((T.tokens_hex(r["input_ids"]) + ":" + str(int(r["loss_start"]))).encode()).hexdigest()[:20]
    p = f"{H}/r0-ref/{rid}.json"
    if os.path.exists(p) and os.path.exists(p[:-5] + ".npy"):
        s = json.load(open(p)); ok += 1
        g[s["trainer_git"]] = g.get(s["trainer_git"], 0) + 1; c[s["chip"]] = c.get(s["chip"], 0) + 1
print(json.dumps({"train_refs": ok, "of": len(rows), "trainer_git": g, "chip": c}))
