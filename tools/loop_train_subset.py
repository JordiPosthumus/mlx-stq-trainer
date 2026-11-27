#!/usr/bin/env python3
"""The rows of each training set that have a boundary-20 entry in any of the given roots (production can stop short of a
set's last rows), written for tools/loop_decontam.py, plus a probe file with the longest rows (memory / timing probe).

  python tools/loop_train_subset.py --entries a/entries,b/entries-studio --set pilot=pilot/rows.clean.jsonl \
      --set think16k=think16k/rows.clean.jsonl --out train-r2 [--probe 10]
Writes <out>/<name>.subset.jsonl per set, <out>/probe.jsonl and <out>/subset.json (counts and token totals).
"""
import argparse
import json
import sys
from pathlib import Path

TREE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TREE / "src"))
from exl3_mlx import stqtrain as T  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--entries", required=True, help="comma-separated entry roots")
    ap.add_argument("--set", action="append", required=True, help="NAME=rows.jsonl (a decontaminated rows file)")
    ap.add_argument("--probe", type=int, default=10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    idx = T.index_entries(*[Path(r) for r in a.entries.split(",")])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary, allrows = {}, []
    for spec in a.set:
        name, path = spec.split("=", 1)
        rows = [json.loads(x) for x in Path(path).read_text().split("\n") if x.strip()]
        have = [r for r in rows if T.tokens_hex(r["input_ids"][:-1]) in idx]
        dst = out / f"{name}.subset.jsonl"
        if dst.exists():
            raise SystemExit(f"{dst} exists (never overwrite a rows file)")
        dst.write_text("".join(json.dumps(r) + "\n" for r in have))
        summary[name] = {"source": path, "rows": len(rows), "with_entry": len(have),
                         "tokens": sum(len(r["input_ids"]) - 1 for r in have),
                         "sup": sum(r.get("kind", "sup") == "sup" for r in have),
                         "think": sum(r.get("mode") == "think" for r in have)}
        allrows += have
    probe = sorted(allrows, key=lambda r: len(r["input_ids"]), reverse=True)[:a.probe]
    (out / "probe.jsonl").write_text("".join(json.dumps(dict(r, kind="sup")) + "\n" for r in probe))
    summary["probe"] = {"rows": len(probe), "tokens": [len(r["input_ids"]) - 1 for r in probe]}
    (out / "subset.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
