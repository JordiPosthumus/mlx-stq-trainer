"""Build the cross-chip TRAINING identity smoke subset (AMENDMENT_DRAFT_M5MAX F1) from the frozen round-0 rows:
whole groups (by id, file order) + one val task, with meta in the frozen format. Prints the row list + shas.
  python make_r0_smoke.py <frozen dir> <out dir> <group ids comma> <val task>"""
import hashlib
import json
import sys
from pathlib import Path

fro, out, gids, vtask = Path(sys.argv[1]), Path(sys.argv[2]), [int(x) for x in sys.argv[3].split(",")], sys.argv[4]
out.mkdir(parents=True, exist_ok=False)


def take(name, keep):
    raw = (fro / name).read_text().splitlines()
    rows = [l for l in raw if l.strip()]
    mobj = json.loads((fro / (name + ".meta.json")).read_text())
    meta = mobj["rows"] if isinstance(mobj, dict) else mobj
    sel = [i for i, m in enumerate(meta) if keep(m)]
    (out / ("r0smoke" + name[len("round0"):])).write_text("\n".join(rows[i] for i in sel) + "\n")
    m2 = [meta[i] for i in sel]
    (out / ("r0smoke" + name[len("round0"):] + ".meta.json")).write_text(json.dumps({"rows": m2} if isinstance(mobj, dict) else m2))
    return sel, m2, [len(json.loads(rows[i])["input_ids"]) for i in sel]


ts, tm, tl = take("round0.rows.jsonl", lambda m: m["group"] in gids)
vs, vm, vl = take("round0-val.rows.jsonl", lambda m: m["task"] == vtask)
assert sorted({m["group"] for m in tm}) == sorted(gids), "missing groups"
rec = {"train_rows_frozen_index": ts, "train": [(i, m["group"], m["role"], m.get("neg_class"), n) for i, m, n in zip(ts, tm, tl)],
       "val_rows_frozen_index": vs, "val_task": vtask, "val_lengths": vl,
       "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir())}}
(out / "SMOKE_ROWS.json").write_text(json.dumps(rec, indent=1))
print(json.dumps(rec, indent=1))
