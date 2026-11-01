"""Routes-only full-depth routing dump (coordinator 2026-11-01, Jason's expert-usage question): the SPEC itself on CPU
(dsv41.prefix_stq StqPrefixProducer, device cpu, layer_major_step(batched=False) = per-sequence, the dsv41-cpu
producer's numerics) over layers 0..35 of the STQ pack, recording every layer's router decision at
DeepSeekGate.select (top-k of scores + bias; the hook cpu_spec_ref.py uses - block.Layer wraps the gate in TapedGate,
which calls the inner select()) and the route weights at DeepSeekGate.combine. No entries are written; L36-39 come
from tools/routing_dump.py on the same rows (same pack, same expert numbering).

Positions: the row is the trainer's input_ids[:-1] (S tokens); route row p decides the logit for token p + 1, the
same mapping routing_dump.py uses. Fails loudly if a layer records no / several selections or a shape differs from
[S, top_k].

  python cpu_routes.py --spec SPEC --prefix-src SRC --root VIEW --rows rows.npz --sidecars DIR --out DIR \
      [--keys FILE] [--threads 8] [--layers 0-35]
rows.npz: arrays row_<key> (int64 input_ids[:-1]); sidecars sidecar_<key>.npz (exl3_mlx.prefix.engram_rows).
Out: routes_<key>.npz {L<i>_idx int16 [S, k], L<i>_w float32 [S, k]} (resumable: an existing file is skipped after
a shape check), routes.json (binding: chip, torch, threads, spec source hashes, pack identity, per-row seconds).
Then: tools/routing_dump.py --report-only over gate masses built by --merge (see routes_merge in routing_dump)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def parse_layers(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--prefix-src", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--sidecars", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keys", default="")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--layers", default="0-35")
    a = ap.parse_args()
    sys.path.insert(0, os.path.expanduser(a.spec))
    sys.path.insert(0, os.path.expanduser(a.prefix_src))
    import torch
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    from dsv41 import prefix_cuda as pc, prefix_stq, prefix as sp, moe as moe_mod
    from dsv41.engram import dequant_rows
    from exl3_mlx.prefix import engram_rows as er, root_view as rv

    root = Path(os.path.expanduser(a.root))
    out = Path(os.path.expanduser(a.out))
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads((root / "config.json").read_text())["text_config"]
    manifest = json.loads((root / "engram" / "engram-manifest.json").read_text())
    token_map = er.load_token_map(root, config)
    layout = er.layout_from_manifest(config, manifest)
    msha = hashlib.sha256((root / "engram" / "engram-manifest.json").read_bytes()).hexdigest()
    z = np.load(os.path.expanduser(a.rows))
    keys = sorted(k[4:] for k in z.files if k.startswith("row_"))
    if a.keys:
        want = [w.strip() for w in Path(os.path.expanduser(a.keys)).read_text().split() if w.strip()]
        miss = [w for w in want if f"row_{w}" not in z.files]
        if miss:
            raise SystemExit(f"--keys not in {a.rows}: {miss[:5]}")
        keys = want
    layers = parse_layers(a.layers)
    top_k = int(config["num_experts_per_tok"])
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                          check=True).stdout.strip()

    rec = {"layer": None, "sel": [], "w": []}
    orig_select, orig_combine = moe_mod.DeepSeekGate.select, moe_mod.DeepSeekGate.combine

    def select(self, scores):
        idx = orig_select(self, scores)
        if rec["layer"] is not None:
            rec["sel"].append(idx.detach().clone())
        return idx

    def combine(self, scores, indices):
        w = orig_combine(self, scores, indices)
        if rec["layer"] is not None:
            rec["w"].append(w.detach().to(torch.float32).clone())
        return w
    moe_mod.DeepSeekGate.select, moe_mod.DeepSeekGate.combine = select, combine

    prefix_stq._sp.install()
    prod = prefix_stq.StqPrefixProducer(root, boundary=36, device="cpu")
    binding = {"tool": "cpu_routes", "producer_numerics": "dsv41-cpu per-sequence (layer_major_step batched=False)",
               "dsv41_source_sha256": sp.source_sha256(), "stq_source_sha256": prefix_stq._sp.stq_source_sha256(),
               "model": rv.pack_identity(root), "numerics": prod.numerics(), "torch": torch.__version__,
               "device": f"cpu ({platform.machine()}, {platform.mac_ver()[0]}, {chip})", "threads": a.threads,
               "rows_sha256": hashlib.sha256(Path(os.path.expanduser(a.rows)).read_bytes()).hexdigest(),
               "layers": layers, "top_k": top_k, "rows": {}}
    meta_p = out / "routes.json"
    if meta_p.exists():
        old = json.loads(meta_p.read_text())
        for k in ("dsv41_source_sha256", "stq_source_sha256", "model", "rows_sha256", "layers"):
            if old.get(k) != binding[k]:
                raise SystemExit(f"{meta_p}: {k} differs from this run; use a fresh --out")
        binding["rows"] = old.get("rows", {})

    for key in keys:
        row = z[f"row_{key}"].reshape(-1).astype(np.int64)
        S = len(row)
        dst = out / f"routes_{key}.npz"
        if dst.exists():
            got = np.load(dst)
            if all(got[f"L{i}_idx"].shape == (S, top_k) for i in layers):
                continue
            raise SystemExit(f"{dst}: exists with a wrong shape; refusing to overwrite")
        side = er.SidecarRows(Path(os.path.expanduser(a.sidecars)) / f"sidecar_{key}.npz", row, token_map, config,
                              layout, msha)

        def gather(layer, hashes):
            ids = np.asarray(hashes)[:, :, config["engram_layer_ids"].index(layer)]
            unique, inverse = np.unique(ids, return_inverse=True)
            value = dequant_rows(side.read_rows(layer, unique), torch.bfloat16)
            return value[torch.from_numpy(inverse.reshape(-1).astype(np.int64))].reshape(*ids.shape, 256)

        t0 = time.monotonic()
        states = [prod.initial_state(row)]
        hashes = er.hash_ids(row.reshape(1, -1), token_map, config, layout)
        arrs = {}
        for i in range(max(layers) + 1):
            block = prod.build_layer(i)
            eng = [gather(i, hashes)] if i in config["engram_layer_ids"] else None
            rec["layer"], rec["sel"], rec["w"] = i, [], []
            states = pc.layer_major_step(block, states, eng, device="cpu", state_device="cpu", bank=prod.bank,
                                         depth=prod.depth, consume=True, batched=False)
            rec["layer"] = None
            del block
            prod.bank.discard()
            if i not in layers:
                continue
            if len(rec["sel"]) != 1 or len(rec["w"]) != 1:
                raise SystemExit(f"row {key} layer {i}: {len(rec['sel'])} selections / {len(rec['w'])} weight sets "
                                 f"recorded (want 1 each)")
            idx = rec["sel"][0].reshape(-1, top_k)
            w = rec["w"][0].reshape(-1, top_k)
            if idx.shape[0] != S or w.shape[0] != S:
                raise SystemExit(f"row {key} layer {i}: {idx.shape[0]} route rows != S {S}")
            arrs[f"L{i}_idx"] = idx.numpy().astype(np.int16)
            arrs[f"L{i}_w"] = w.numpy().astype(np.float32)
        tmp = out / f".routes_{key}.tmp.npz"
        np.savez(tmp, **arrs)
        os.replace(tmp, dst)
        dt = time.monotonic() - t0
        binding["rows"][key] = {"S": S, "seconds": round(dt, 1),
                                "sha256": hashlib.sha256(dst.read_bytes()).hexdigest()}
        meta_p.write_text(json.dumps(binding, indent=1))
        print(f"{time.strftime('%F %T')} {key}: S {S} in {dt:.0f}s ({dt / S * 1000:.1f} ms/token)", flush=True)
    meta_p.write_text(json.dumps(binding, indent=1))
    print("done")


if __name__ == "__main__":
    main()
