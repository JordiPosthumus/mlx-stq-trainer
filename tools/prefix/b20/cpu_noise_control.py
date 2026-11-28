#!/usr/bin/env python3
"""Noise-floor control entries for mlx_b20_validate.py --control-entries: the CPU SPEC producer itself, with its state
perturbed ONCE by bf16-rounding-sized noise, VALIDATION ONLY (never training: the binding says so and its sha differs
from every training binding, so the trainer's (producer, binding) allow-list refuses these entries).

Per row, two sequences run through the spec's own layers exactly as cpu_spec_produce_swap.py runs them (dsv41
StqPrefixProducer on CPU, pair-major reader, MLX decode swap, layer_major_step(batched=False) = per-sequence
bit-identical):
  A  the reference: must reproduce the stored dsv41-cpu entry (--ref-entries) bit for bit, else the row is refused
     (this host / thread count / code is not the producer's, and the control would measure something else);
  U  A's state after layer --at with +-1 bf16 ulp on a random --frac of the h elements (seeded per row).
U's boundary-20 state is written as an entry (kv0-kv3 stored empty, as the producer stores them at boundary 20).

Why: the boundary-20 state is chaotic in bf16 rounding (2026-11-27, mini, think16k rows): a single +-1 ulp
perturbation of 20% of h after layer 0 moves the per-token state by a median ~10-15% by layer 19, as much as the GPU
port's own rounding differences do, so a GPU-vs-CPU difference is only meaningful against this floor.

  tools/with_gpu_lock.sh noise-control -- python tools/prefix/b20/cpu_noise_control.py --spec ~/kforge-prefix/spec \
      --prefix-src <merged src> --root <view-r2> --rows rows.npz --sidecars sidecars --ref-entries entries \
      --keys lp000002,lp000012 --out <scratch>/control --threads 12
(the MLX decode swap runs Metal kernels, hence the GPU lock).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def perturb_bits(bits: np.ndarray, frac: float, seed: int) -> np.ndarray:
    """+-1 on the bf16 bit pattern (one ulp toward / away from zero) of a random `frac` of the elements. Zeros and
    non-finite values are left alone (+-1 on +0 / -0 would wrap to a NaN pattern)."""
    rng = np.random.default_rng(seed)
    mask = rng.random(bits.shape) < frac
    step = (rng.integers(0, 2, bits.shape).astype(np.int16) * 2 - 1)
    u = bits.view(np.uint16)
    mask &= ((u & 0x7FFF) != 0) & ((u & 0x7F80) != 0x7F80)
    out = bits.view(np.int16).copy()
    out[mask] += step[mask]
    return out.view(bits.dtype)


def row_seed(seed: int, key: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}:{key}".encode()).digest()[:8], "little")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--prefix-src", required=True)
    ap.add_argument("--root", required=True, help="the CPU producer's view (padded names, as produce_*.sh pass it)")
    ap.add_argument("--rows", required=True)
    ap.add_argument("--sidecars", required=True)
    ap.add_argument("--ref-entries", required=True, help="the stored dsv41-cpu entries A must reproduce")
    ap.add_argument("--keys", required=True, help="comma-separated row keys (lpNNNNNN)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--at", type=int, default=0, help="perturb the state after this layer")
    ap.add_argument("--frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--boundary", type=int, default=20)
    a = ap.parse_args()
    sys.path.insert(0, os.path.expanduser(a.spec))
    sys.path.insert(0, os.path.expanduser(a.prefix_src))
    import torch
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    from dsv41 import prefix_cuda as pc, prefix_stq
    from dsv41.engram import dequant_rows
    from exl3_mlx.prefix import engram_rows as er
    from exl3_mlx.prefix.writer import MlxPrefixWriter, entry_name

    root = Path(os.path.expanduser(a.root))
    config = json.loads((root / "config.json").read_text())["text_config"]
    manifest = json.loads((root / "engram" / "engram-manifest.json").read_text())
    token_map = er.load_token_map(root, config)
    layout = er.layout_from_manifest(config, manifest)
    msha = hashlib.sha256((root / "engram" / "engram-manifest.json").read_bytes()).hexdigest()
    z = np.load(os.path.expanduser(a.rows))
    keys = [k.strip() for k in a.keys.split(",") if k.strip()]
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                          check=True).stdout.strip()
    prefix_stq._sp.install()  # the same install order as cpu_spec_produce_swap.py
    spec_ = importlib.util.spec_from_file_location("pair_major_swap", HERE.parent / "pair_major_swap.py")
    pms = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(pms)
    pair_major = pms.install_for_root(root)
    sys.path.insert(0, str(HERE))
    import mlx_decode_swap
    swap = mlx_decode_swap.install("mlx")
    prod = prefix_stq.StqPrefixProducer(root, boundary=a.boundary, device="cpu")
    import mlx.core as mx
    binding = {"producer": "dsv41-cpu", "producer_version": 1, "boundary": a.boundary,
               "key": {"tokens": "input_ids[:-1]", "training": True, "checkpoint_blocks": True},
               "noise_control": {"perturb_after_layer": a.at, "frac": a.frac, "ulp": 1, "seed": a.seed,
                                 "tool": "tools/prefix/b20/cpu_noise_control.py"},
               "use": "VALIDATION ONLY (noise-floor control for mlx_b20_validate.py); never training",
               "device": f"cpu ({platform.machine()}, {chip})", "torch": torch.__version__, "weights_format": "stq",
               "stq_decode": swap["version"], **({"pair_major": pair_major} if pair_major else {})}
    writer = MlxPrefixWriter(a.out, binding, run_id="cpu-noise-control", host_id=platform.node(),
                             producer="dsv41-cpu", producer_class="dsv41-cpu-noisectl/" + "-".join(chip.lower().split()),
                             start_floor_gb=8, stop_floor_gb=5)

    def t_bits(t):
        return t.contiguous().view(torch.int16).numpy().view(np.uint16)

    for k in keys:
        tok = z[f"row_{k}"].reshape(-1).astype(np.int64)
        ref_dir = Path(a.ref_entries) / entry_name(tok)
        if (Path(a.out) / entry_name(tok) / "entry.json").exists():
            print(json.dumps({"key": k, "skip": "control entry exists"}), flush=True)
            continue
        side = er.SidecarRows(Path(a.sidecars) / f"sidecar_{k}.npz", tok, token_map, config, layout, msha)
        hashes = er.hash_ids(tok.reshape(1, -1), token_map, config, layout)

        def gather(layer):
            ids = np.asarray(hashes)[:, :, config["engram_layer_ids"].index(layer)]
            unique, inverse = np.unique(ids, return_inverse=True)
            value = dequant_rows(side.read_rows(layer, unique), torch.bfloat16)
            return value[torch.from_numpy(inverse.reshape(-1).astype(np.int64))].reshape(*ids.shape, 256)

        t0 = time.monotonic()
        states = [prod.initial_state(tok)]
        for i in range(a.boundary):
            block = prod.build_layer(i)
            eng = gather(i) if i in config["engram_layer_ids"] else None
            states = pc.layer_major_step(block, states, None if eng is None else [eng] * len(states), device="cpu",
                                         state_device="cpu", bank=prod.bank, depth=prod.depth, consume=True,
                                         batched=False)
            del block
            prod.bank.discard()
            if i == a.at:
                h, pre, kv = states[0]
                hu = torch.from_numpy(perturb_bits(t_bits(h), a.frac, row_seed(a.seed, k)).view(np.int16).copy())
                states.append((hu.view(torch.bfloat16), pre.clone(), tuple(t.clone() for t in kv)))
        (ha, pa, _), (hu, pu, _) = states
        ref = mx.load(str(ref_dir / "state.safetensors"))
        same = (np.array_equal(np.array(ref["h"].view(mx.uint16)), t_bits(ha))
                and np.array_equal(np.array(ref["pre"]), pa.numpy()))
        if not same:
            raise SystemExit(f"{k}: the unperturbed run does not reproduce {ref_dir} bit for bit; refusing (wrong "
                             f"host / threads / code for this control)")
        S = len(tok)
        state = {"h": t_bits(hu), "pre": pu.contiguous().numpy()}
        for nm, dt in (("kv0", np.uint16), ("kv1", np.uint16), ("kv2", np.int32), ("kv3", np.uint8)):
            state[nm] = np.zeros((1, S, 0), dtype=dt)
        writer.put(tok, state, group_rows=[tok], engram_source={"sidecar_sha256": side.receipt["key"]},
                   numerics={"per_sequence": True, "torch_threads": a.threads, "reference_reproduced": True})
        print(json.dumps({"key": k, "S": S, "seconds": round(time.monotonic() - t0, 1), "reference_reproduced": True}),
              flush=True)


if __name__ == "__main__":
    main()
