"""Incremental scale-0 reference pass for round 0 (coordinator: overlap the step-0 reference with production).
For every row (train and/or val) whose prefix entry has landed and passes its receipt + sha check, compute the
per-token reference log-prob at lora_scale 0 with the SAME zero-LoRA structure the trainer uses (exact: 0 * z = 0),
and write <ref-dir>/<row_id>.npy + <row_id>.json (host, chip, os_build, mlx, arch, trainer git, entry dir, producer,
binding, entry sha). Rows already done are skipped; rerun as entries arrive. r0_train --ref-dir reuses a reference only
when its sidecar's chip class and entry match the training host and row (else it recomputes).
  MLX_METAL_GPU_ARCH=applegpu_g16s tools/with_gpu_lock.sh r0-ref -- python tools/r0_reference.py --pack <pack> \
      --entries <root> --data round0.rows.jsonl [--val round0-val.rows.jsonl] --ref-dir <dir> [--limit N]"""
import argparse
import json
import socket
import sys
import time
from pathlib import Path

import numpy as np

TREE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TREE / "src"))
sys.path.insert(0, str(TREE / "bench"))
sys.path.insert(0, str(TREE / "tools"))
import benchlib  # noqa: E402
from exl3_mlx import block  # noqa: E402
from exl3_mlx import stqtrain as T  # noqa: E402
from exl3_mlx.memguard import MemGuard  # noqa: E402
from exl3_mlx.precision import require_tier_a  # noqa: E402
import r0_train as R0  # noqa: E402
import power  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    for k in ("pack", "entries", "data", "ref_dir"):
        ap.add_argument("--" + k.replace("_", "-"), required=True)
    ap.add_argument("--val")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-power-check", action="store_true",
                    help="short checks only (coordinator: battery is acceptable for a few rows); never for full passes")
    a = ap.parse_args()
    tier = require_tier_a()
    why = None if a.no_power_check else power.preflight()
    if why:
        raise SystemExit(f"power preflight refuses: {why}")
    env = benchlib.environment(TREE)
    idx = T.index_entries(*a.entries.split(","))
    rows = []
    for path, val in ((a.data, False), (a.val, True)):
        if not path:
            continue
        raw = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
        for i, r in enumerate(raw):
            key = T.tokens_hex(r["input_ids"][:-1])
            if key in idx:
                rows.append({"i": i, "input_ids": r["input_ids"], "loss_start": int(r["loss_start"]), "entry": idx[key],
                             "val": val})
    out = Path(a.ref_dir)
    out.mkdir(parents=True, exist_ok=True)
    todo = [r for r in rows if not (out / f"{R0.row_id(r)}.npy").exists()]
    if a.limit:
        todo = todo[:a.limit]
    print(json.dumps({"rows_with_entries": len(rows), "todo": len(todo)}), flush=True)
    if not todo:
        return
    # continuous, not start-only (2026-10-31 Vejas incident); the swap-surge rule arms at loaded() below, i.e. once the
    # model is resident AND the first row's forward has allocated its buffers (vakarismb 19:53: load-time swap burst on
    # an idle host), or after 5 min regardless; the low-free rule is on throughout
    guard = MemGuard(log=lambda m: print(m, flush=True), swap_armed=False, arm_cap_s=300.0).start()
    model = T.Model(a.pack)
    zero = T.init_lora(model.weights, model.layers, block.SITES, 1, 0)
    zero = {L: {s: (x * 0, y) for s, (x, y) in d.items()} for L, d in zero.items()}  # A = 0, B = 0
    chip = (env.get("device") or {}).get("device_name")
    for r in todo:
        why = None if a.no_power_check else power.midrun()
        if why:  # rows already written survive; rerun when power is back
            print(json.dumps({"power_stop": why, "pmset": power.record()}), flush=True)
            break
        rec = T.entry_receipt(r["entry"])  # receipt + state sha before use
        t0 = time.perf_counter()
        lp = model.logprob(r, zero, 0.0).astype(np.float32)
        rid = R0.row_id(r)
        np.save(out / f"{rid}.npy", lp)
        (out / f"{rid}.json").write_text(json.dumps({
            "row_id": rid, "val": r["val"], "row": r["i"], "tokens": int(lp.size), "host": socket.gethostname(),
            "chip": chip, "os_build": env.get("os_build"), "mlx": env.get("mlx"), "arch": env.get("MLX_METAL_GPU_ARCH"),
            "trainer_git": env.get("git") or env.get("build_stamp"), "entry": str(r["entry"]),
            "producer": rec["producer"], "binding_sha256": rec["binding_sha256"],
            "entry_sha256": json.loads((Path(r["entry"]) / "entry.json").read_text()).get("sha256"),
            "seconds": time.perf_counter() - t0, "tier": tier}))
        print(json.dumps({"row": r["i"], "val": r["val"], "tokens": int(lp.size), "s": round(time.perf_counter() - t0, 1)}),
              flush=True)
        guard.loaded()  # explicit signal: model resident + first forward done (idempotent)
    guard.stop()


if __name__ == "__main__":
    main()
