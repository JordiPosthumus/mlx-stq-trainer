"""Routing-dump provenance check (round-0 agent 2026-11-01): per-token top-k expert picks AND route weights at L36-39
from a given trainer tree's own Model.forward (keep=True -> store["idx"/"w"]), on the first 2 train rows + the first
val row of the frozen round-0 data. Run once per tree; --compare checks the npz files are bitwise equal.
  python route_pin_check.py run <tree> <zerob|empty> <out.npz> <pack> <entries> <frozen dir>
  python route_pin_check.py compare a.npz b.npz [c.npz ...]
zerob = an rank-8 wq_a+wo_b LoRA with B = 0 (the pinned tree requires those sites; B = 0 is the base model exactly);
empty = no adapter (what routing_dump.py runs; c1 trees only)."""
import sys
from pathlib import Path

import numpy as np


def run(tree, mode, out, pack, entries, frozen):
    sys.path.insert(0, str(Path(tree) / "src"))
    sys.path.insert(0, str(Path(tree) / "tools"))
    from exl3_mlx import stqtrain as T
    import r0_train as R
    model = T.Model(pack)
    idx = T.index_entries(entries)
    fro = Path(frozen)
    train = [r for g in R.load_groups(fro / "round0.rows.jsonl", idx, 16384, fro / "round0.summary.json") for r in g]
    val = [r for g in R.load_groups(fro / "round0-val.rows.jsonl", idx, 16384, fro / "round0.summary.json", val=True)
           for r in g]
    rows = train[:2] + val[:1]
    lora = (T.init_lora(model.weights, model.layers, ("wq_a", "wo_b"), 8, 1) if mode == "zerob"
            else {L: {} for L in model.layers})
    arrs = {}
    for n, r in enumerate(rows):
        _, _, saved, _ = model.forward(r, lora, 1.0, keep=True)
        for L in model.layers:
            st = saved[L][2]
            arrs[f"r{n}_L{L}_idx"] = np.array(st["idx"][0]).astype(np.int32)
            arrs[f"r{n}_L{L}_w"] = np.array(st["w"][0].astype(T.mx.float32) if hasattr(st["w"][0], "astype")
                                            else st["w"][0]).astype(np.float32)
        del saved
        arrs[f"r{n}_row"] = np.array([r["i"], len(r["input_ids"])])
    np.savez(out, **arrs)
    print(f"{tree} {mode}: {len(rows)} rows -> {out}")


def compare(paths):
    zs = [np.load(p) for p in paths]
    keys = sorted(zs[0].files)
    bad = []
    for z, p in zip(zs[1:], paths[1:]):
        if sorted(z.files) != keys:
            bad.append(f"{p}: key set differs")
            continue
        for k in keys:
            if zs[0][k].shape != z[k].shape or not np.array_equal(zs[0][k].view(np.uint8), z[k].view(np.uint8)):
                bad.append(f"{p}: {k} differs")
    toks = sum(zs[0][k].shape[0] for k in keys if k.endswith("_idx"))
    print(("IDENTICAL" if not bad else "DIFFERENT") + f": {len(paths)} files, {len(keys)} arrays, "
          f"{toks} (row, layer) token-rows of picks + weights" + ("" if not bad else "\n  " + "\n  ".join(bad[:20])))
    return 0 if not bad else 1


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(*sys.argv[2:8])
    else:
        sys.exit(compare(sys.argv[2:]))
