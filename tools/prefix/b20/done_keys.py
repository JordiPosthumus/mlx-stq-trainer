"""print the row keys (from rows npz) that have an entry in any of the given cache dirs.
2026-11-04 fix: 23 hex keys are shared by two row ids (identical token rows, e.g. t0075/t0349); every row id
sharing a produced hex is printed (previously only the last id per hex, so pilot rows never counted as done).
Also prints the duplicate partners of row ids already in done_m.txt (the M5 side is computed by an inline copy
of the old logic inside the running b20_prefix.sh, which is not edited while it runs)."""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
z = np.load(sys.argv[1])
want = defaultdict(list)
for k in z.files:
    want[z[k].astype("<i8").tobytes().hex()].append(k[4:])
partners = {rid: ids for ids in want.values() if len(ids) > 1 for rid in ids}
out = set()
for d in sys.argv[2:]:
    for f in Path(d).glob("*/entry.json"):
        try:
            hx = json.loads(f.read_text())["key"]["tokens_hex"]
        except Exception:
            continue
        out.update(want.get(hx, ()))
mh = Path("moved_hex.txt")  # rolling verified-copy-then-delete: prefixes now only on the M5 Mover (out_studio)
if mh.exists():
    for hx in mh.read_text().split():
        out.update(want.get(hx, ()))
dm = Path("done_m.txt")
if dm.exists():
    for line in dm.read_text().split():
        out.update(partners.get(line, ()))
for rid in sorted(out):
    print(rid)
