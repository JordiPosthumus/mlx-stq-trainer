"""CPU only: how many frozen round-0 rows (train + val) have a MANIFEST-listed entry in the view but no reference yet."""
import hashlib, json, sys
from pathlib import Path
sys.path.insert(0, str(Path.home() / "kforge-mlxtrainer/tree-r0pin/src"))
from exl3_mlx import stqtrain as T  # noqa: E402
H = Path.home() / "kforge-mlxtrainer"
idx = T.index_entries(str(H / "ref-view"))
n = have = todo = 0
for f in ("round0.rows.jsonl", "round0-val.rows.jsonl"):
    for l in (H / "r0data-frozen" / f).read_text().splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        n += 1
        if T.tokens_hex(r["input_ids"][:-1]) not in idx:
            continue
        have += 1
        rid = hashlib.sha256((T.tokens_hex(r["input_ids"]) + f":{int(r['loss_start'])}").encode()).hexdigest()[:20]
        todo += not (H / "r0-ref" / f"{rid}.npy").exists()
print(json.dumps({"rows": n, "with_entries": have, "todo": todo, "refs": len(list((H / "r0-ref").glob("*.npy"))) if (H / "r0-ref").exists() else 0}))
