"""Produce prefix entries with the SPEC itself on CPU (dsv41.prefix_stq StqPrefixProducer, device cpu,
layer_major_step(batched=False) = per-sequence, bit-identical to DecoderBlock.forward and independent of group
composition) — producer id "dsv41-cpu" (never "dsv41-cuda": these are Mac-produced entries for the Mac trainer and
must not be mistaken for the 3090's). Training-only, Mac-trainer-only.

Engram rows from verified sidecars (set equality vs locally recomputed hashes; built from the release tables or the
proven-equal sushi container). Entries: exl3-frozen-prefix-disk-v1 via exl3_mlx.prefix.writer (group receipts,
disk guard, immutability).

  python cpu_spec_produce.py --spec SPEC --prefix-src SRC --root VIEW --rows rows.npz --sidecars DIR --out CACHE \
      --group 4 --threads 8 --run-id ID --host-id HOST [--limit N]
rows.npz: arrays named row_<k> (int64 prefix token ids = the trainer's input_ids[:-1]); sidecars sidecar_<k>.npz.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--prefix-src", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--sidecars", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--group", type=int, default=4)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--host-id", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--keys", default="", help="file with one row key per line (without row_); default all")
    ap.add_argument("--allow-studio", action="store_true", help="writer refuses the Studio unless set (keep it small: "
                    "sync entries off and free them)")
    ap.add_argument("--decode", choices=["torch", "mlx", "check"], default="torch",
                    help="STQ trellis decode: the spec's torch ops (default), the MLX/Metal decode (tools/prefix/"
                         "mlx_decode_swap.py; must be proven byte-identical first), or check = both, compared")
    ap.add_argument("--max-groups", type=int, default=0, help="stop after N groups (so a loop can release the lock)")
    ap.add_argument("--start-floor-gb", type=float, default=40.0)
    ap.add_argument("--stop-floor-gb", type=float, default=20.0)
    ap.add_argument("--boundary", type=int, default=20, help="frozen prefix layers 0..boundary-1 (B20 arm: 20)")
    a = ap.parse_args()
    sys.path.insert(0, os.path.expanduser(a.spec))
    sys.path.insert(0, os.path.expanduser(a.prefix_src))
    import torch
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    from dsv41 import prefix_cuda as pc, prefix_stq, prefix as sp
    from dsv41.engram import dequant_rows
    from exl3_mlx.prefix import engram_rows as er, root_view as rv
    from exl3_mlx.prefix.writer import MlxPrefixWriter, entry_name

    root = Path(os.path.expanduser(a.root))
    config = json.loads((root / "config.json").read_text())["text_config"]
    manifest = json.loads((root / "engram" / "engram-manifest.json").read_text())
    token_map = er.load_token_map(root, config)
    layout = er.layout_from_manifest(config, manifest)
    msha = hashlib.sha256((root / "engram" / "engram-manifest.json").read_bytes()).hexdigest()
    z = np.load(os.path.expanduser(a.rows))
    keys = sorted(k for k in z.files if k.startswith("row_"))
    if a.keys:
        want = [ln.strip() for ln in Path(os.path.expanduser(a.keys)).read_text().split() if ln.strip()]
        missing = [w for w in want if f"row_{w}" not in z.files]
        if missing:
            raise SystemExit(f"--keys: not in {a.rows}: {missing[:5]}")
        keys = [f"row_{w}" for w in want]
    if a.limit:
        keys = keys[: a.limit]
    rows = {k: z[k].reshape(-1).astype(np.int64) for k in keys}

    # CPU bytes differ per chip (Accelerate GEMM summation order; M4 Pro vs M5 Pro differ from layer 1 on), so the
    # chip is part of the binding and of the per-row producer class (LEARNINGS O12, coordinator 2026-10-31)
    import subprocess
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                          check=True).stdout.strip()
    producer_class = "dsv41-cpu/" + "-".join(chip.lower().split())
    prefix_stq._sp.install()
    # pack revision 2.0 stores routed experts pair-major (trellis_pm): read them in pack order (no-op on 1.0)
    import importlib.util
    _pms = importlib.util.spec_from_file_location("pair_major_swap", Path(__file__).resolve().parents[1] / "pair_major_swap.py")
    pair_major_swap = importlib.util.module_from_spec(_pms)
    _pms.loader.exec_module(pair_major_swap)
    pair_major = pair_major_swap.install_for_root(root)
    swap = None
    if a.decode != "torch":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import mlx_decode_swap
        swap = mlx_decode_swap.install(a.decode)
    prod = prefix_stq.StqPrefixProducer(root, boundary=a.boundary, device="cpu")
    numerics = {**prod.numerics(), "expert_batching": "per-sequence (layer_major_step batched=False; bit-identical "
                "to DecoderBlock.forward, group-invariant)"}
    binding = {"producer": "dsv41-cpu", "producer_version": 1, "boundary": a.boundary,
               "key": {"tokens": "input_ids[:-1]", "training": True, "checkpoint_blocks": True},
               "dsv41_source_sha256": sp.source_sha256(), "stq_source_sha256": prefix_stq._sp.stq_source_sha256(),
               "kv2": "empty (the boundary layer's indexer recomputes it)" if sp.kv2_droppable(config, a.boundary) else "stored",
               **({"kv0_kv1_kv3": "empty (boundary 20: layer 20 is the kv, index and candidate source and recomputes "
                   "shared_kv / index keys / candidates from its own input before any read)"} if a.boundary == 20 else {}),
               "model": rv.pack_identity(root), "numerics": numerics, "weights_format": "stq",
               "state_layout": {k: config[k] for k in ("hidden_size", "hc_mult", "head_dim", "index_head_dim")},
               "torch": torch.__version__, "device": f"cpu ({platform.machine()}, {platform.mac_ver()[0]}, {chip})",
               "engram_rows": "verified sidecars from the release tables / proven-equal sushi container",
               "use": "Mac trainer only, training rows only (review F1-F4 open)",
               **({"pair_major": pair_major} if pair_major else {})}
    writer = MlxPrefixWriter(a.out, binding, run_id=a.run_id, host_id=a.host_id, producer="dsv41-cpu",
                             producer_class=producer_class, allow_studio=a.allow_studio, start_floor_gb=a.start_floor_gb, stop_floor_gb=a.stop_floor_gb)
    out = Path(os.path.expanduser(a.out))
    logf = (out / f"produce-{a.run_id}.log").open("a")

    def log(m):
        line = f"{time.strftime('%F %T')} {m}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    # entries moved to the M5 Mover and removed here by the verified rolling delete are listed in <out>/.moved_elsewhere
    moved_file = out / ".moved_elsewhere"
    moved = set(moved_file.read_text().split()) if moved_file.exists() else set()
    todo = [k for k in keys if not (out / entry_name(rows[k]) / "entry.json").exists() and entry_name(rows[k]) not in moved]
    log(f"{len(keys)} rows, {len(todo)} to produce, group {a.group}, threads {a.threads}, binding producer dsv41-cpu, boundary {a.boundary}, class {producer_class}")
    if not todo:
        log("nothing to produce")
        sys.exit(3)  # produce_loop.sh: all assigned rows exist
    for g0 in range(0, len(todo), a.group):
        if a.max_groups and g0 // a.group >= a.max_groups:
            break
        grp = todo[g0:g0 + a.group]
        side = {k: er.SidecarRows(Path(os.path.expanduser(a.sidecars)) / f"sidecar_{k[4:]}.npz", rows[k], token_map,
                                  config, layout, msha) for k in grp}

        def gather(k, layer, hashes):
            ids = np.asarray(hashes)[:, :, config["engram_layer_ids"].index(layer)]
            unique, inverse = np.unique(ids, return_inverse=True)  # spec EngramBank.gather
            value = dequant_rows(side[k].read_rows(layer, unique), torch.bfloat16)
            return value[torch.from_numpy(inverse.reshape(-1).astype(np.int64))].reshape(*ids.shape, 256)

        t0 = time.monotonic()
        states = [prod.initial_state(rows[k]) for k in grp]
        hashes = [er.hash_ids(rows[k].reshape(1, -1), token_map, config, layout) for k in grp]
        for i in range(a.boundary):
            block = prod.build_layer(i)
            eng = ([gather(k, i, h) for k, h in zip(grp, hashes)] if i in config["engram_layer_ids"]
                   else None)
            states = pc.layer_major_step(block, states, eng, device="cpu", state_device="cpu", bank=prod.bank,
                                         depth=prod.depth, consume=True, batched=False)
            del block
            prod.bank.discard()
        toks = sum(len(rows[k]) for k in grp)
        for k, (h, pre, kv) in zip(grp, states):
            state = {"h": h.contiguous().view(torch.int16).numpy().view(np.uint16),
                     "pre": pre.contiguous().numpy(),
                     "kv0": kv[0].contiguous().view(torch.int16).numpy().view(np.uint16),
                     "kv1": kv[1].contiguous().view(torch.int16).numpy().view(np.uint16),
                     "kv2": kv[2].contiguous().numpy(), "kv3": kv[3].contiguous().numpy()}
            if a.boundary == 20:  # PLAN_B20 s10: layer 20 (kv + index + candidate source) recomputes kv0/kv1/kv3
                S = state["h"].shape[1]  # from its own input before reading them; the layer-14 arrays ([1, S/2, *])
                for nm, dt in (("kv0", np.uint16), ("kv1", np.uint16), ("kv3", np.uint8)):  # are dead state, and the
                    state[nm] = np.zeros((1, S, 0), dtype=dt)  # writer keys every array on [1, S]: stored EMPTY
            writer.put(rows[k], state, group_rows=[rows[kk] for kk in grp],
                       engram_source={"sidecar_sha256": side[k].receipt["key"]},
                       numerics={"per_sequence": True, "expert_batching": "layer_major_step(batched=False)",
                                 "torch_threads": a.threads, "nice": os.nice(0),
                                 "stq_decode": ({"path": "torch", "impl": "dsv41.stq.decode_lut"} if swap is None else
                                                {"path": a.decode, "impl": "exl3_mlx.stq.decode (MLX Metal, swapped in "
                                                 "for dsv41.stq.decode_lut)", **swap["version"]})})
        dt = time.monotonic() - t0
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30  # bytes on macOS
        log(f"group {g0 // a.group}: {len(grp)} rows / {toks} tokens in {dt:.0f}s "
            f"({dt / len(grp):.0f} s/row, {dt / toks * 1000:.2f} ms/token) load1 {os.getloadavg()[0]:.2f} "
            f"maxrss {rss:.1f}GB keys {','.join(k[4:] for k in grp)}")
    if swap is not None:
        log(f"decode swap: {json.dumps(mlx_decode_swap.summary(swap))}")
    log("done")


if __name__ == "__main__":
    main()
