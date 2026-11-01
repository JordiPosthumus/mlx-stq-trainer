"""Final coverage check for a round's frozen data on a sync target: every row of the frozen train file must have
exactly ONE sha-verified entry (MANIFEST.sha256 line) across the class dirs, and every val row must have one in the
val class dir. Read-only (ssh cat/ls only).

  python check_frozen_coverage.py HOST ROOT TRAIN.jsonl VAL.jsonl VAL_CLASS
"""
from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from exl3_mlx.prefix.writer import entry_name  # noqa: E402


def manifests(host, root):
    out = subprocess.run(["ssh", host, f"cd {root} && for d in $(ls -1); do [ -f $d/MANIFEST.sha256 ] && "
                                       f"awk -v c=$d '{{split($2,a,\"/\"); print c, a[1]}}' $d/MANIFEST.sha256; done; true"],
                         capture_output=True, text=True, check=True).stdout
    return [tuple(line.split()) for line in out.split("\n") if line.strip()]


def names_of(path):
    return [entry_name(np.asarray(json.loads(line)["input_ids"], dtype=np.int64)[:-1]) for line in open(path)]


def main():
    host, root, train, val, val_class = sys.argv[1:6]
    rows = manifests(host, root)
    where = {}
    for cls, n in rows:
        where.setdefault(n, []).append(cls)
    tn, vn = names_of(train), names_of(val)
    t_missing = [i for i, n in enumerate(tn) if n not in where]
    t_multi = [i for i, n in enumerate(tn) if len(set(where.get(n, []))) > 1]
    v_missing = [i for i, n in enumerate(vn) if val_class not in where.get(n, [])]
    v_multi = [i for i, n in enumerate(vn) if len(set(where.get(n, []))) > 1]
    per_class = Counter(where[n][0] for n in tn if n in where)
    print(json.dumps({"host": host, "root": root, "train_rows": len(tn), "train_covered": len(tn) - len(t_missing),
                      "train_missing_idx": t_missing[:20], "train_in_two_classes": t_multi[:20],
                      "train_by_class": dict(per_class), "val_rows": len(vn), "val_covered": len(vn) - len(v_missing),
                      "val_missing_idx": v_missing[:20], "val_in_two_classes": v_multi[:20]}, indent=1))
    ok = not (t_missing or t_multi or v_missing or v_multi)
    print("COVERAGE OK" if ok else "COVERAGE INCOMPLETE")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
